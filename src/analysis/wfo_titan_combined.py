"""
Titan Strategy Combined WFO (Buy & Sell)
========================================
Integrates both Buy-Side and Sell-Side models into a single portfolio simulation.
- Buys: Target gain > 20bps, Prob > 0.7, TP=20, SL=10
- Sells: Target drop > 15bps, Prob > 0.55, TP=-10, SL=50
- Execution: Limit Orders (95% Fill Rate)
- Sizing: Kelly-Lite
- Constraints: max 20 concurrent trades (shared)
"""

import polars as pl
import lightgbm as lgb
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import glob
import os
import gc
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score

# Config Import
from src.core import titan_config as cfg

def get_ftmo_cost(pair, entry_price):
    """Calculate total cost in basis points (Spread + Commission)."""
    spread_pips = cfg.FTMO_SPREADS_PIPS.get(pair, cfg.DEFAULT_SPREAD_PIPS)
    
    # Approx pip value in bps
    if 'JPY' in pair:
        spread_bps = (spread_pips * 0.01) / entry_price * 10000
    else:
        spread_bps = (spread_pips * 0.0001) / entry_price * 10000
        
    return spread_bps + cfg.COMMISSION_BPS

def run_portfolio_sim(signals_buy, signals_sell, tick_root, rv_median=1.0):
    """
    Simulate portfolio performance with both Long and Short trades.
    Handles conflict resolution, concurrency limits, and shared exposure.
    rv_median: Median volatility for dynamic TP/SL scaling.
    """
    if len(signals_buy) == 0 and len(signals_sell) == 0:
        return 0, 0, 0, 0, 0, 0.0

    # Combine signals into one candidates list
    candidates = []
    
    # Process Buy Signals
    for row in signals_buy.iter_rows(named=True):
        rv = row.get('rv_15m', 1.0)
        prob = row['prob']
        scale = 1.0
        if cfg.DYNAMIC_TPSL and rv_median > 0:
            scale = max(cfg.TPSL_SCALE_MIN, min(cfg.TPSL_SCALE_MAX, rv / rv_median))
        
        # Phase 3: Model-Predicted TP (disabled)
        tp_value = cfg.BUY_TP_BPS
        if cfg.MODEL_PREDICTED_TP and 'predicted_tp' in row:
            pred_tp = row['predicted_tp']
            if pred_tp >= cfg.MIN_PREDICTED_TP:
                tp_value = pred_tp
        elif cfg.CONFIDENCE_SCALED_TP:
            # Phase 4: Confidence-Scaled TP
            # Higher probability → wider TP to capture more upside
            confidence_boost = 1 + (prob - cfg.BUY_PROB_THRESHOLD) * cfg.CONFIDENCE_SCALE_FACTOR
            tp_value = cfg.BUY_TP_BPS * confidence_boost
        elif cfg.DYNAMIC_TPSL:
            tp_value = cfg.BUY_TP_BPS * scale
        
        candidates.append({
            'time': row['timestamp'],
            'pair': row['pair'],
            'type': 'BUY',
            'prob': prob,
            'price': row['close'],
            'tp': tp_value,
            'sl': cfg.BUY_SL_BPS,           # Keep SL FIXED
            'rv': rv,
            'scale': scale,
            'id': f"BUY_{row['pair']}_{row['timestamp']}"
        })
        
    # Process Sell Signals
    for row in signals_sell.iter_rows(named=True):
        rv = row.get('rv_15m', 1.0)
        prob = row['prob']
        scale = 1.0
        if cfg.DYNAMIC_TPSL and rv_median > 0:
            scale = max(cfg.TPSL_SCALE_MIN, min(cfg.TPSL_SCALE_MAX, rv / rv_median))
        
        # Phase 3: Model-Predicted TP (disabled)
        tp_value = cfg.SELL_TP_BPS
        if cfg.MODEL_PREDICTED_TP and 'predicted_tp' in row:
            pred_tp = row['predicted_tp']
            if pred_tp >= cfg.MIN_PREDICTED_TP:
                tp_value = -abs(pred_tp)
        elif cfg.CONFIDENCE_SCALED_TP:
            # Phase 4: Confidence-Scaled TP
            confidence_boost = 1 + (prob - cfg.SELL_PROB_THRESHOLD) * cfg.CONFIDENCE_SCALE_FACTOR
            tp_value = cfg.SELL_TP_BPS * confidence_boost  # Already negative
        elif cfg.DYNAMIC_TPSL:
            tp_value = cfg.SELL_TP_BPS * scale
        
        candidates.append({
            'time': row['timestamp'],
            'pair': row['pair'],
            'type': 'SELL',
            'prob': prob,
            'price': row['close'],
            'tp': tp_value,
            'sl': cfg.SELL_SL_BPS,           # Keep SL FIXED
            'rv': rv,
            'scale': scale,
            'id': f"SELL_{row['pair']}_{row['timestamp']}"
        })
        
    # Sort by time
    candidates.sort(key=lambda x: x['time'])
    
    # Simulation State
    active_trades = []
    closed_trades = []
    equity_curve = [0]
    
    # Tick data cache
    tick_cache = {}
    
    total_pnl = 0.0
    max_concurrent = 0
    margin_utilization = [] # Simple count for now
    
    # Iterate through chronological candidate signals
    # Note: real simulation would step tick-by-tick. Here we approximate by stepping signal-by-signal
    # and resolving any active trades that would have closed before the current signal.
    
    # --- OPTIMIZED SIMULATION ---
    # 1. Pre-calculate outcomes for ALL candidates (Vectorized I/O)
    # Group by (pair, yyyymm) to minimize tick loading
    
    # Add 'yyyymm' helper
    for c in candidates:
        c['yyyymm'] = c['time'].strftime('%Y%m')
        
    # Create groups
    groups = {}
    for c in candidates:
        key = (c['pair'], c['yyyymm'])
        if key not in groups: groups[key] = []
        groups[key].append(c)
        
    # Process each group
    for key, group_cands in groups.items():
        pair, yyyymm = key
        
        # Load Ticks
        files = glob.glob(os.path.join(tick_root, pair, f"*{yyyymm}*ticks.parquet"))
        if not files:
            # Mark all as skipped or timeout?
            for c in group_cands:
                c['sim_pnl'] = 0.0
                c['sim_exit_time'] = c['time'] + timedelta(hours=4)
                c['valid'] = False
            continue
            
        try:
            df_ticks = pl.read_parquet(files[0])
            if 'ts' in df_ticks.columns: df_ticks = df_ticks.rename({'ts': 'timestamp'})
            if 'ts_event' in df_ticks.columns: df_ticks = df_ticks.rename({'ts_event': 'timestamp'})
            if 'bid' not in df_ticks.columns: raise ValueError("No bid col")
            
            df_ticks = df_ticks.sort('timestamp')
            
            # Arrays for fast search
            ts_arr = df_ticks['timestamp'].to_numpy() # ns or us
            bid_arr = df_ticks['bid'].to_numpy()
            ask_arr = df_ticks['ask'].to_numpy()
            mid_arr = (bid_arr + ask_arr) / 2.0
            
            # Dynamic Spread Series (BPS)
            spread_arr = (ask_arr - bid_arr) / mid_arr * 10000
            
            for c in group_cands:
                entry_time = c['time']
                expiry_time = entry_time + timedelta(hours=4)
                
                # Robust Conversion for SearchSorted
                start_val = entry_time
                end_val = expiry_time
                
                # If array is int (nanos), convert inputs to nanosecond int
                if np.issubdtype(ts_arr.dtype, np.integer):
                    try:
                        start_val = pd.Timestamp(entry_time).value
                        end_val = pd.Timestamp(expiry_time).value
                    except:
                        pass # Keep as is if fail
                elif np.issubdtype(ts_arr.dtype, np.datetime64):
                     # Ensure matching numpy datetime64
                     start_val = np.datetime64(entry_time)
                     end_val = np.datetime64(expiry_time)

                # Find indexes
                start_idx = np.searchsorted(ts_arr, start_val)
                end_idx = np.searchsorted(ts_arr, end_val)
                
                if start_idx >= len(ts_arr) or start_idx == end_idx:
                    c['sim_pnl'] = 0.0
                    c['sim_exit_time'] = expiry_time
                    c['valid'] = False
                    continue
                    
                # Slice arrays
                mids = mid_arr[start_idx:end_idx]
                ts_slice = ts_arr[start_idx:end_idx]
                spread_slice = spread_arr[start_idx:end_idx]
                
                entry_price = c['price']
                entry_price = c['price']
                if cfg.USE_KELLY_SIZING:
                    # Kelly-Lite: Scale size by probability edge
                    size = max(0.25, min(1.0, (c['prob'] * 2) - 1))
                else:
                    # Flat Sizing: Always full size
                    size = 1.0
                
                # --- Dynamic Entry Cost ---
                entry_spread = spread_slice[0] if len(spread_slice) > 0 else 0
                if cfg.EXECUTION_MODE == 'LIMIT':
                    entry_cost = cfg.COMMISSION_BPS
                else:
                    entry_cost = cfg.COMMISSION_BPS + (entry_spread * 0.5)
                
                c['valid'] = True
                
                # Check outcome
                if c['type'] == 'BUY':
                    tp_price = entry_price * (1 + c['tp']/10000)
                    sl_price = entry_price * (1 - c['sl']/10000)
                    
                    tp_hits = np.where(mids >= tp_price)[0]
                    sl_hits = np.where(mids <= sl_price)[0]
                    
                    if len(tp_hits) > 0 and (len(sl_hits) == 0 or tp_hits[0] < sl_hits[0]):
                        # TP HIT
                        hit_idx = tp_hits[0]
                        if cfg.EXECUTION_MODE == 'LIMIT':
                            exit_cost = cfg.COMMISSION_BPS
                        else:
                            exit_spread = spread_slice[hit_idx]
                            exit_cost = cfg.COMMISSION_BPS + (exit_spread * 0.5)
                            
                        # PnL = Dist - EntryCost - ExitCost
                        c['sim_pnl'] = (c['tp'] - entry_cost - exit_cost) * size
                        try:
                           c['sim_exit_time'] = pd.to_datetime(ts_slice[hit_idx])
                        except:
                           c['sim_exit_time'] = expiry_time
                           
                    elif len(sl_hits) > 0:
                        # SL HIT
                        hit_idx = sl_hits[0]
                        # SL is always Market Exit (Taker)
                        # LIMIT Mode: Pays spread on SL exit
                        exit_spread = spread_slice[hit_idx]
                        exit_cost = cfg.COMMISSION_BPS + (exit_spread * 0.5)
                            
                        c['sim_pnl'] = (-c['sl'] - entry_cost - exit_cost) * size
                        try:
                           c['sim_exit_time'] = pd.to_datetime(ts_slice[hit_idx])
                        except:
                           c['sim_exit_time'] = expiry_time
                           
                    else:
                        # TIMEOUT
                        final_ret = (mids[-1] - entry_price) / entry_price * 10000
                        exit_spread = spread_slice[-1]
                        exit_cost = cfg.COMMISSION_BPS + (exit_spread * 0.5)
                        
                        c['sim_pnl'] = (final_ret - entry_cost - exit_cost) * size
                        c['sim_exit_time'] = expiry_time
                        
                elif c['type'] == 'SELL':
                    tp_dict = abs(c['tp'])
                    sl_dist = abs(c['sl'])
                    tp_price = entry_price * (1 - tp_dict/10000)
                    sl_price = entry_price * (1 + sl_dist/10000)
                    
                    tp_hits = np.where(mids <= tp_price)[0]
                    sl_hits = np.where(mids >= sl_price)[0]
                    
                    if len(tp_hits) > 0 and (len(sl_hits) == 0 or tp_hits[0] < sl_hits[0]):
                        # TP HIT (Sell)
                        hit_idx = tp_hits[0]
                        if cfg.EXECUTION_MODE == 'LIMIT':
                            exit_cost = cfg.COMMISSION_BPS
                        else:
                            exit_spread = spread_slice[hit_idx]
                            exit_cost = cfg.COMMISSION_BPS + (exit_spread * 0.5)
                            
                        c['sim_pnl'] = (tp_dict - entry_cost - exit_cost) * size
                        try:
                           c['sim_exit_time'] = pd.to_datetime(ts_slice[hit_idx])
                        except:
                           c['sim_exit_time'] = expiry_time
                           
                    elif len(sl_hits) > 0:
                        # SL HIT (Sell)
                        hit_idx = sl_hits[0]
                        exit_spread = spread_slice[hit_idx]
                        exit_cost = cfg.COMMISSION_BPS + (exit_spread * 0.5)
                            
                        c['sim_pnl'] = (-sl_dist - entry_cost - exit_cost) * size
                        try:
                           c['sim_exit_time'] = pd.to_datetime(ts_slice[hit_idx])
                        except:
                           c['sim_exit_time'] = expiry_time
                           
                    else:
                        # TIMEOUT
                        final_ret = (mids[-1] - entry_price) / entry_price * 10000
                        exit_spread = spread_slice[-1]
                        exit_cost = cfg.COMMISSION_BPS + (exit_spread * 0.5)
                        
                        c['sim_pnl'] = (-final_ret - entry_cost - exit_cost) * size
                        c['sim_exit_time'] = expiry_time

        except Exception as e:
            print(f"Error loading ticks {key}: {e}")
            for c in group_cands:
                c['sim_pnl'] = 0.0
                c['sim_exit_time'] = c['time'] + timedelta(hours=4)
                c['valid'] = False

    # 2. Chronological Portfolio Loop (Fast)
    # candidates are already sorted by time
    
    total_pnl = 0.0
    active_trades = []
    closed_trades = []
    equity_curve = [0]
    max_concurrent = 0
    
    for cand in candidates:
        if not cand.get('valid', False): continue
        
        current_time = cand['time']
        
        # 2.1 Update Active Trades
        active_still_open = []
        for trade in active_trades:
            # Check exit time
            exit_ts = trade['sim_exit_time']
            
            # Robust comparison (tz)
            # Standardize to naive
            if hasattr(exit_ts, 'tzinfo') and exit_ts.tzinfo is not None:
                exit_ts = exit_ts.replace(tzinfo=None)
            
            if hasattr(current_time, 'tzinfo') and current_time.tzinfo is not None:
                 current_time = current_time.replace(tzinfo=None)
                 
            # If exit_ts <= current_time, trade is closed
            is_closed = False
            try:
                if exit_ts <= current_time: is_closed = True
            except:
                # Fallback
                 if pd.to_datetime(exit_ts) <= pd.to_datetime(current_time): is_closed = True
            
            if is_closed:
                total_pnl += trade['sim_pnl']
                equity_curve.append(total_pnl)
                closed_trades.append(trade)
            else:
                active_still_open.append(trade)
                
        active_trades = active_still_open
        max_concurrent = max(max_concurrent, len(active_trades))
        
        # 2.2 Constraints
        if len(active_trades) >= cfg.MAX_CONCURRENT: continue
        
        # 2.3 Fill Rate (Simulation)
        if np.random.random() > cfg.FILL_RATE: continue
        
        # 2.4 Conflict Check (Pyramiding Limit)
        # Old: if any(t['pair'] == cand['pair'] for t in active_trades): continue
        
        # New: Count active trades for this pair
        same_pair_count = sum(1 for t in active_trades if t['pair'] == cand['pair'])
        if same_pair_count >= cfg.MAX_PER_PAIR: continue
        
        # Optional: Prevent hedging SAME pair if not desired? 
        # (e.g. if Long, don't Short).
        # FTMO allows hedging. Assuming we allow concurrent Long+Short or Stacked Longs.
        # Ideally we might want to prevent opposing trades if spread is high, but let's keep it simple.
        
        # 2.5 Take Trade
        active_trades.append(cand)
        
    # Final close
    for trade in active_trades:
        total_pnl += trade['sim_pnl']
        equity_curve.append(total_pnl)
        closed_trades.append(trade)

    # Stats
    net_pnl = equity_curve[-1] if len(equity_curve) > 0 else 0
    n_trades = len(closed_trades)
    
    max_dd = 0
    if len(equity_curve) > 0:
        eq = np.array(equity_curve)
        peak = np.maximum.accumulate(eq)
        dds = peak - eq
        max_dd = dds.max()
        
    # Breakdown
    pnl_buy = 0.0
    pnl_sell = 0.0
    trd_buy = 0
    trd_sell = 0
    dd_buy = 0.0
    dd_sell = 0.0
    
    if n_trades > 0:
        df_trades = pd.DataFrame(closed_trades)
        buy_t = df_trades[df_trades['type'] == 'BUY']
        sell_t = df_trades[df_trades['type'] == 'SELL']
        
        if not buy_t.empty:
            pnl_buy = buy_t['sim_pnl'].sum()
            trd_buy = len(buy_t)
            # Buy DD
            buy_eq = buy_t['sim_pnl'].cumsum().to_numpy()
            buy_peak = np.maximum.accumulate(buy_eq)
            dd_buy = (buy_peak - buy_eq).max()
            
        if not sell_t.empty:
            pnl_sell = sell_t['sim_pnl'].sum()
            trd_sell = len(sell_t)
            # Sell DD
            sell_eq = sell_t['sim_pnl'].cumsum().to_numpy()
            sell_peak = np.maximum.accumulate(sell_eq)
            dd_sell = (sell_peak - sell_eq).max()
            
        # Per-pair breakdown
        pair_stats = df_trades.groupby(['pair', 'type']).agg(
            pnl=('sim_pnl', 'sum'),
            cnt=('sim_pnl', 'count')
        ).reset_index().to_dict('records')
    else:
        pair_stats = []
            
    return net_pnl, n_trades, max_dd, max_concurrent, pnl_buy, pnl_sell, trd_buy, trd_sell, dd_buy, dd_sell, pair_stats


def wfo_titan_combined():
    print("=== Titan COMBINED (Buy+Sell) Walk-Forward Optimization ===")
    print(f"Config: MaxConcurrent={cfg.MAX_CONCURRENT}, Exec={cfg.EXECUTION_MODE}\n")
    
    tick_root = cfg.TICK_ROOT
    
    # 1. Load Data
    print("Loading Data...")
    df_ohlc = pl.concat([pl.read_parquet(f) for f in glob.glob('data/ml/features_ohlc/*.parquet')])
    df_micro = pl.concat([pl.read_parquet(f) for f in glob.glob('data/ml/features_micro/*.parquet')])
    df = df_ohlc.join(df_micro, on=['timestamp', 'pair'], how='inner').drop_nulls()
    print(f"Columns after load: {df.columns}")
    if 'target_max_gain' in df.columns:
        print("ALERT: target_max_gain found in input data!")
    else:
        print("ALERT: target_max_gain NOT found in input data!")
    
    EXCLUDE_PAIRS = ['USDCHF', 'EURCHF', 'AUDNZD']
    df = df.filter(~pl.col('pair').is_in(EXCLUDE_PAIRS))
    
    le = LabelEncoder()
    df = df.with_columns(pl.Series(le.fit_transform(df['pair'].to_numpy())).alias('pair_id'))
    df = df.with_columns([
        pl.col('timestamp').dt.hour().alias('hour'),
        pl.col('timestamp').dt.weekday().alias('dow')
    ])
    
    # Lagged Features
    print("Generating Features...")
    lag_features = ['vol_24h', 'vol_4h', 'rsi_14', 'roc_1h', 'roc_4h', 'spread_avg', 'rv_15m']
    lags = [1, 4, 16, 32, 48, 96]
    df = df.sort(['pair', 'timestamp'])
    for feat in lag_features:
        for lag in lags:
            df = df.with_columns(
                pl.col(feat).shift(lag).over('pair').alias(f'{feat}_lag{lag}')
            )
    df = df.drop_nulls()
    
    # Targets
    # Check if target_max_gain exists (it should, from input files)
    if 'target_max_gain' not in df.columns:
        print("Calculating target_max_gain...")
        df = df.with_columns(
            pl.col('high').shift(-16).over('pair').alias('fwd_high_16')
        )
        df = df.with_columns(
            ((pl.col('fwd_high_16') - pl.col('close')) / pl.col('close') * 10000).alias('target_max_gain')
        )
    
    # SELL Target (Likely missing, so we calc)
    print("Calculating target_max_drop...")
    df = df.with_columns(
        pl.col('low').shift(-16).over('pair').alias('fwd_low_16')
    )
    df = df.with_columns(
        ((pl.col('fwd_low_16') - pl.col('close')) / pl.col('close') * 10000).alias('target_max_drop')
    )

    df = df.filter(pl.col('target_max_gain').is_not_null() & pl.col('target_max_drop').is_not_null())
    
    # Feature List
    base_features = ['vol_24h', 'vol_4h', 'vol_1h', 'rsi_14', 'roc_1h', 'roc_4h', 
                     'dist_sma50', 'dist_sma200', 'stoch_24h', 'rv_15m', 'spread_avg', 'tick_count']
    context = ['pair_id', 'hour', 'dow']
    lagged_cols = [f'{feat}_lag{lag}' for feat in lag_features for lag in lags]
    features = base_features + context + lagged_cols
    
    # Define Windows
    windows = [
        ('2018-12-31', '2019-01-01', '2019-06-30', '2019 H1'),
        ('2019-06-30', '2019-07-01', '2019-12-31', '2019 H2'),
        ('2019-12-31', '2020-01-01', '2020-06-30', '2020 H1'),
        ('2020-06-30', '2020-07-01', '2020-12-31', '2020 H2'),
        ('2020-12-31', '2021-01-01', '2021-06-30', '2021 H1'),
        ('2021-06-30', '2021-07-01', '2021-12-31', '2021 H2'),
        ('2021-12-31', '2022-01-01', '2022-06-30', '2022 H1'),
        ('2022-06-30', '2022-07-01', '2022-12-31', '2022 H2'),
        ('2022-12-31', '2023-01-01', '2023-06-30', '2023 H1'),
        ('2023-06-30', '2023-07-01', '2023-12-31', '2023 H2'),
        ('2023-12-31', '2024-01-01', '2024-06-30', '2024 H1'),
        ('2024-06-30', '2024-07-01', '2024-12-31', '2024 H2'),
        ('2024-12-31', '2025-01-01', '2025-06-30', '2025 H1'),
    ]
    
    total_net_pnl = 0
    overall_equity = [0]
    
    print(f"{'Window':<8} | {'PNL':<8} | {'Trds':<6} | {'DD':<6} | {'BuySig':<6} | {'SellSig':<7} | {'BuyPnL':<8} | {'SellPnL':<8} | {'BuyDD':<6} | {'SellDD':<6}")
    print("=" * 110)
    
    all_res = []
    all_pair_stats = {}  # Aggregate per-pair stats across all windows
    
    for i, (train_end, test_start, test_end, label) in enumerate(windows):
        
        # Split Data
        df_train = df.filter(pl.col('timestamp').cast(pl.Date).cast(pl.Utf8) < train_end)
        df_test = df.filter(
            (pl.col('timestamp').cast(pl.Date).cast(pl.Utf8) >= test_start) & 
            (pl.col('timestamp').cast(pl.Date).cast(pl.Utf8) <= test_end)
        )
        
        if len(df_train) < 1000 or len(df_test) < 100:
            print(f"{label} SKIP")
            continue
            
        X_train = df_train.select(features).to_numpy()
        X_test = df_test.select(features).to_numpy()
        
        # --- TRAIN BUY MODEL ---
        # Target: > 20bps gain
        y_train_buy = (df_train['target_max_gain'].to_numpy() > cfg.BUY_TARGET_BPS).astype(int)
        
        params = cfg.LGB_PARAMS.copy()
        boost_rounds = params.pop('num_boost_round', 500)
        
        model_buy = lgb.train(
            params,
            lgb.Dataset(X_train, label=y_train_buy, categorical_feature=[len(base_features)]),
            num_boost_round=boost_rounds
        )
        probs_buy = model_buy.predict(X_test)
        
        # --- TRAIN BUY TP REGRESSION MODEL (Phase 3) ---
        predicted_tp_buy = None
        if cfg.MODEL_PREDICTED_TP:
            # Target: target_max_gain (max favorable excursion in bps)
            y_train_tp = df_train['target_max_gain'].to_numpy()
            
            reg_params = {'objective': 'regression', 'verbosity': -1, 'learning_rate': 0.05}
            model_tp_buy = lgb.train(
                reg_params,
                lgb.Dataset(X_train, label=y_train_tp, categorical_feature=[len(base_features)]),
                num_boost_round=300  # Faster for regression
            )
            predicted_tp_buy = model_tp_buy.predict(X_test) * cfg.TP_DISCOUNT  # Apply discount
        
        # Buy Signals
        mask_buy = probs_buy > cfg.BUY_PROB_THRESHOLD
        signals_buy = df_test.filter(pl.Series(mask_buy)).with_columns(pl.Series('prob', probs_buy[mask_buy]))
        
        # Add predicted_tp column if available
        if predicted_tp_buy is not None:
            signals_buy = signals_buy.with_columns(pl.Series('predicted_tp', predicted_tp_buy[mask_buy]))
        
        # --- TRAIN SELL MODEL ---
        # Target: < -15bps drop (Balanced config)
        y_train_sell = (df_train['target_max_drop'].to_numpy() < cfg.SELL_TARGET_BPS).astype(int)
        
        model_sell = lgb.train(
            params,
            lgb.Dataset(X_train, label=y_train_sell, categorical_feature=[len(base_features)]),
            num_boost_round=boost_rounds
        )
        probs_sell = model_sell.predict(X_test)
        
        # --- TRAIN SELL TP REGRESSION MODEL (Phase 3) ---
        predicted_tp_sell = None
        if cfg.MODEL_PREDICTED_TP and 'fwd_low_16' in df_train.columns:
            # Target: fwd_low_16 (max drop, negative values)
            y_train_tp_sell = np.abs(df_train['fwd_low_16'].to_numpy())  # Take absolute
            
            model_tp_sell = lgb.train(
                reg_params,
                lgb.Dataset(X_train, label=y_train_tp_sell, categorical_feature=[len(base_features)]),
                num_boost_round=300
            )
            predicted_tp_sell = model_tp_sell.predict(X_test) * cfg.TP_DISCOUNT
        
        # Sell Signals
        mask_sell = probs_sell > cfg.SELL_PROB_THRESHOLD
        signals_sell = df_test.filter(pl.Series(mask_sell)).with_columns(pl.Series('prob', probs_sell[mask_sell]))
        
        # Add predicted_tp column if available
        if predicted_tp_sell is not None:
            signals_sell = signals_sell.with_columns(pl.Series('predicted_tp', predicted_tp_sell[mask_sell]))
        
        # Compute rv_median from training data for dynamic TP/SL scaling
        rv_median = df_train['rv_15m'].median() if 'rv_15m' in df_train.columns else 1.0
        
        # --- SIMULATE PORTFOLIO ---
        # --- SIMULATE PORTFOLIO ---
        pnl, trades, dd, concurrency, pnl_buy, pnl_sell, trd_buy, trd_sell, dd_buy, dd_sell, pair_stats = run_portfolio_sim(signals_buy, signals_sell, tick_root, rv_median)
        
        # Aggregate pair stats
        for ps in pair_stats:
            key = (ps['pair'], ps['type'])
            if key not in all_pair_stats:
                all_pair_stats[key] = {'pnl': 0.0, 'cnt': 0}
            all_pair_stats[key]['pnl'] += ps['pnl']
            all_pair_stats[key]['cnt'] += ps['cnt']
        
        # Store
        all_res.append(pnl)
        
        print(f"{label:<8} | {pnl:<8.0f} | {trades:<6} | {dd:<6.0f} | {len(signals_buy):<6} | {len(signals_sell):<7} | {pnl_buy:<8.0f} | {pnl_sell:<8.0f} | {dd_buy:<6.0f} | {dd_sell:<6.0f}")
        
        total_net_pnl += pnl
        
    print("=" * 60)
    print(f"TOTAL PNL: {total_net_pnl:.0f} bps")
    
    # Per-Pair Summary
    print("\n=== Per-Pair Breakdown (All Windows) ===")
    print(f"{'Pair':<8} | {'Side':<5} | {'PnL':>10} | {'Count':>6} | {'EV':>8}")
    print("-" * 50)
    
    sorted_stats = sorted(all_pair_stats.items(), key=lambda x: x[1]['pnl'], reverse=True)
    for (pair, side), stats in sorted_stats:
        ev = stats['pnl'] / stats['cnt'] if stats['cnt'] > 0 else 0
        print(f"{pair:<8} | {side:<5} | {stats['pnl']:>10.0f} | {stats['cnt']:>6} | {ev:>8.2f}")

if __name__ == '__main__':
    wfo_titan_combined()
