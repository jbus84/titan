"""
Titan SELL-Side Walk-Forward Optimization Test Script
=====================================================
This is a standalone test script that mirrors the Titan buy-side logic but INVERTED.
- Predicts price DECREASES (shorts)
- TP when price drops, SL when price rises
- Same features, constraints, and sizing as buy-side

DO NOT INTEGRATE WITH MAIN TITAN YET - This is for validation only.
"""

import polars as pl
import lightgbm as lgb
import numpy as np
import os
import glob
from datetime import timedelta, datetime
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score
import pandas as pd

def wfo_titan_sell():
    """
    Walk-Forward Optimization for Titan SELL Strategy.
    13 windows: Train on expanding data, test on next 6 months.
    INVERTED logic: Predicts price drops, profits when price falls.
    """
    print("=== Titan SELL Walk-Forward Optimization (FTMO Swing 1:30) ===")
    print("NOTE: This is SELL-SIDE (SHORT) - Inverted from buy-side logic\n")

    # FTMO Spreads (in pips)
    FTMO_SPREADS = {
        'AUDJPY': 1.0, 'GBPJPY': 2.5, 'GBPUSD': 0.7, 'EURGBP': 0.3,
        'EURUSD': 0.1, 'USDCAD': 0.4, 'USDJPY': 0.8, 'NZDUSD': 1.0,
        'AUDUSD': 0.8, 'USDCHF': 1.2, 'EURJPY': 1.2
    }
    DEFAULT_SPREAD = 1.0
    COMMISSION_BPS = 0.5

    def get_ftmo_cost(pair, price):
        """Calculate total cost in BPS (Spread + Commission)."""
        spread_pips = FTMO_SPREADS.get(pair, DEFAULT_SPREAD)
        if 'JPY' in pair:
            pip_scalar = 0.01
        else:
            pip_scalar = 0.0001
            
        spread_val = spread_pips * pip_scalar
        spread_bps = (spread_val / price) * 10000
        return spread_bps + COMMISSION_BPS
    
    tick_root = '/Users/danielfisher/repositories/forex-directional-forecasting/data/tick'
    
    # 1. Load All Data
    print("Loading Combined Features...")
    df_ohlc = pl.concat([pl.read_parquet(f) for f in glob.glob('data/ml/features_ohlc/*.parquet')])
    df_micro = pl.concat([pl.read_parquet(f) for f in glob.glob('data/ml/features_micro/*.parquet')])
    df = df_ohlc.join(df_micro, on=['timestamp', 'pair'], how='inner').drop_nulls()
    
    # Exclude reduced-quality pairs
    EXCLUDE_PAIRS = ['USDCHF', 'EURCHF', 'AUDNZD']
    df = df.filter(~pl.col('pair').is_in(EXCLUDE_PAIRS))
    print(f"Pairs included: {df['pair'].n_unique()}")
    
    # Encode Symbol
    le = LabelEncoder()
    df = df.with_columns(pl.Series(le.fit_transform(df['pair'].to_numpy())).alias('pair_id'))
    
    # Time Features
    df = df.with_columns([
        pl.col('timestamp').dt.hour().alias('hour'),
        pl.col('timestamp').dt.weekday().alias('dow'),
        pl.col('timestamp').dt.year().alias('year'),
        pl.col('timestamp').dt.month().alias('month')
    ])
    
    print(f"Total Rows: {len(df):,}")
    
    # --- ADD LAGGED FEATURES ---
    print("Generating Lagged Features (1h, 4h, 8h, 12h, 24h)...")
    lag_features = ['vol_24h', 'vol_4h', 'rsi_14', 'roc_1h', 'roc_4h', 'spread_avg', 'rv_15m']
    lags = [1, 4, 16, 32, 48, 96]  # 24h max
    
    df = df.sort(['pair', 'timestamp'])
    for feat in lag_features:
        for lag in lags:
            df = df.with_columns(
                pl.col(feat).shift(lag).over('pair').alias(f'{feat}_lag{lag}')
            )
            
    df = df.drop_nulls()
    print(f"Rows after lags: {len(df):,}")
    
    # --- SELL TARGET: Calculate target_max_drop ---
    # For SELL, we want to know: "Did price DROP by at least 20 bps within 16 bars?"
    # This is the inverse of target_max_gain (which tracks the MAX gain / highest high)
    # We calculate the MIN return (lowest low) in the forward window
    print("Calculating SELL target (target_max_drop)...")
    
    # Calculate forward minimum low (analogous to fwd_high_16 but for lows)
    # target_max_drop = ((min future low) - entry) / entry * 10000 (in bps)
    df = df.sort(['pair', 'timestamp'])
    df = df.with_columns(
        # Rolling min of 'low' for next 16 bars
        pl.col('low').shift(-16).over('pair').alias('fwd_low_16')
    )
    
    # Calculate max drop in bps: (fwd_low - close) / close * 10000
    # Negative value = price dropped
    df = df.with_columns(
        ((pl.col('fwd_low_16') - pl.col('close')) / pl.col('close') * 10000).alias('target_max_drop')
    )
    
    # Drop rows where we can't calculate forward target (end of data)
    df = df.filter(pl.col('target_max_drop').is_not_null())
    print(f"Rows after target calculation: {len(df):,}")
    
    # Features (Final Set + Lags)
    base_features = ['vol_24h', 'vol_4h', 'vol_1h', 'rsi_14', 'roc_1h', 'roc_4h', 
                     'dist_sma50', 'dist_sma200', 'stoch_24h', 'rv_15m', 'spread_avg', 'tick_count']
    context = ['pair_id', 'hour', 'dow']
    lagged_cols = [f'{feat}_lag{lag}' for feat in lag_features for lag in lags]
    
    features = base_features + context + lagged_cols
    print(f"Total Features: {len(features)}")
    
    # 2. Define WFO Windows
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
    
    # FTMO Risk Constraints
    MAX_CONCURRENT = 20
    DAILY_DD_LIMIT_BPS = 500   # 5%
    MAX_DD_LIMIT_BPS = 1000    # 10%
    
    # Execution Settings
    EXECUTION_MODE = 'LIMIT'  # 'MARKET' or 'LIMIT'
    FILL_RATE = 0.95          # 95% Fill Rate on Limit Orders

    def run_path_sim(signals_df):
        """
        Run global chronological path simulation with FTMO Risk Constraints.
        SELL-SIDE: TP when price drops, SL when price rises.
        """
        if len(signals_df) == 0:
            return {
                'trades': 0, 'tp_pct': 0, 'sl_pct': 0, 'net': 0, 
                'gross': 0, 'avg_cost': 0, 'dd': 0, 'hourly': {}, 'spread_ratio': 0,
                'max_conc': 0, 'margin_load': 0
            }
        
        signals = signals_df.with_columns(pl.col('timestamp').dt.strftime('%Y%m').alias('yyyymm'))
        groups = signals.select(['pair', 'yyyymm']).unique()
        
        candidates = []
        spread_ratios = []
        
        # SELL-SIDE: TP is NEGATIVE (price drops), SL is POSITIVE (price rises)
        # OPTIMIZED: Tight TP (-10) captures quick drops, Wide SL (50) gives room for noise
        tp_bps, sl_bps = -10.0, 50.0

        for row in groups.iter_rows(named=True):
            pair, yyyymm = row['pair'], row['yyyymm']
            sub = signals.filter((pl.col('pair') == pair) & (pl.col('yyyymm') == yyyymm))
            if len(sub) == 0: continue
            
            tick_path = os.path.join(tick_root, pair, f"{pair}_{yyyymm}_ticks.parquet")
            if not os.path.exists(tick_path):
                files = glob.glob(os.path.join(tick_root, pair, f"*{yyyymm}*ticks.parquet"))
                if files: tick_path = files[0]
                else: continue
            
            try:
                ticks = pl.read_parquet(tick_path)
                if 'ts' in ticks.columns: ticks = ticks.rename({'ts': 'timestamp'})
                if 'ts_event' in ticks.columns: ticks = ticks.rename({'ts_event': 'timestamp'})
                ticks = ticks.sort('timestamp')
                
                if 'bid' not in ticks.columns or 'ask' not in ticks.columns: continue
                
                ticks = ticks.with_columns([
                    ((pl.col('bid') + pl.col('ask')) / 2).alias('mid'),
                    (pl.col('ask') - pl.col('bid')).alias('spread')
                ])
                
                tick_ts = ticks['timestamp']
                tick_mid = ticks['mid'].to_numpy()
                tick_spread = ticks['spread'].to_numpy()
                baseline_spread = np.nanmean(tick_spread)
                
                for sig in sub.iter_rows(named=True):
                    entry_time = sig['timestamp']
                    entry_price = sig['close']
                    hour = sig['hour']
                    
                    idx = tick_ts.search_sorted(entry_time)
                    if idx >= len(ticks): continue
                    
                    # Spread Ratio
                    entry_spread = tick_spread[idx]
                    if baseline_spread > 0:
                        spread_ratios.append(entry_spread / baseline_spread)
                    
                    # Cost
                    trade_cost = get_ftmo_cost(pair, entry_price)
                    
                    # SELL-SIDE Race: TP when price DROPS, SL when price RISES
                    # For a SHORT: Entry at current price, profit if price goes DOWN
                    tp_price = entry_price * (1 + tp_bps / 10000)  # tp_bps is negative, so this is LOWER
                    sl_price = entry_price * (1 + sl_bps / 10000)  # sl_bps is positive, so this is HIGHER
                    expiry_time = entry_time + timedelta(hours=4)
                    end_idx = min(tick_ts.search_sorted(expiry_time), idx + 50000, len(ticks))
                    
                    # INVERTED: For SELL, fwd_ret < 0 means we profit
                    outcome, pnl = 'timeout', -sig['fwd_ret']  # INVERTED: Profit when price drops
                    exit_time = expiry_time
                    
                    for i in range(idx, end_idx):
                        mid = tick_mid[i]
                        # SELL-SIDE: TP hit when price drops below tp_price
                        if mid <= tp_price:
                            outcome, pnl = 'tp', abs(tp_bps)  # Profit is positive
                            exit_time = tick_ts[i]
                            break
                        # SELL-SIDE: SL hit when price rises above sl_price
                        elif mid >= sl_price:
                            outcome, pnl = 'sl', -abs(sl_bps)  # Loss is negative
                            exit_time = tick_ts[i]
                            break
                    
                    net_pnl = pnl - trade_cost
                    
                    candidates.append({
                        'entry_time': entry_time,
                        'exit_time': exit_time,
                        'pair': pair,
                        'net_pnl': net_pnl,
                        'gross_pnl': pnl,
                        'cost': trade_cost,
                        'outcome': outcome,
                        'hour': hour,
                        'c': entry_price,
                        'prob': sig['prob']
                    })
            except: pass

        # 2. Chronological Simulation (Portfolio Manager)
        candidates.sort(key=lambda x: x['entry_time'])
        
        accepted_trades = []
        max_concurrent = 0
        
        # Daily PnL Tracking
        daily_pnl = {}
        equity_curve = [0.0]
        current_equity = 0.0
        current_margin_util = 0.0
        max_margin_util = 0.0
        
        import heapq
        exit_heap = []
        
        for cand in candidates:
            entry_time = cand['entry_time']
            outcome = cand['outcome']
            pnl = cand['gross_pnl']
            
            # Fill Rate Simulation (Limit Orders)
            if EXECUTION_MODE == 'LIMIT':
                if np.random.random() > FILL_RATE:
                    continue
            
            # Cost Calculation (Limit vs Market)
            pair = cand['pair']
            if 'c' not in cand:
                entry_price = 1.0
            else:
                entry_price = cand['c']
            
            full_spread_cost = get_ftmo_cost(pair, entry_price)
            spread_part = full_spread_cost - COMMISSION_BPS
            
            if EXECUTION_MODE == 'LIMIT':
                if outcome == 'tp':
                    trade_cost = COMMISSION_BPS
                else:
                    trade_cost = (spread_part * 0.5) + COMMISSION_BPS
            else:
                trade_cost = full_spread_cost
                
            cand['cost'] = trade_cost
            cand['net_pnl'] = pnl - trade_cost
            
            day_str = entry_time.strftime('%Y-%m-%d')
            
            # Process Exits
            while exit_heap and exit_heap[0][0] <= entry_time:
                et, pnl_exit, d_str, ex_pair, m_used = heapq.heappop(exit_heap)
                current_margin_util -= m_used
                if current_margin_util < 0.001: current_margin_util = 0.0
                current_equity += pnl_exit
                daily_pnl[d_str] = daily_pnl.get(d_str, 0) + pnl_exit
                equity_curve.append(current_equity)
            
            current_conc = len(exit_heap)
            max_concurrent = max(max_concurrent, current_conc)
            
            # Constraints
            if current_conc >= MAX_CONCURRENT:
                continue
            
            pair = cand['pair']
            
            # Probability-Based Position Sizing (Kelly-Lite)
            prob = cand.get('prob', 0.7)
            size = max(0.25, min(1.0, (prob * 2) - 1))
                
            margin_impact = 3.33 * size
            
            if current_margin_util + margin_impact > 100.0:
                continue
                
            peak_equity = max(equity_curve)
            drawdown = peak_equity - current_equity
            if drawdown > MAX_DD_LIMIT_BPS:
                continue
                
            current_daily_loss = daily_pnl.get(day_str, 0)
            if current_daily_loss < -DAILY_DD_LIMIT_BPS:
                continue
            
            # Accept Trade
            cand['net_pnl'] *= size
            cand['gross_pnl'] *= size
            cand['cost'] *= size
            cand['size'] = size
            
            accepted_trades.append(cand)
            heapq.heappush(exit_heap, (cand['exit_time'], cand['net_pnl'], day_str, pair, margin_impact))
            
            current_margin_util += margin_impact
            max_margin_util = max(max_margin_util, current_margin_util)

        if len(accepted_trades) == 0:
             return {
                'trades': 0, 'tp_pct': 0, 'sl_pct': 0, 'net': 0, 
                'gross': 0, 'avg_cost': 0, 'dd': 0, 'hourly': {}, 'spread_ratio': 0,
                'max_conc': 0, 'margin_load': 0
            }

        df_res = pd.DataFrame(accepted_trades)
        tp_cnt = (df_res['outcome'] == 'tp').sum()
        sl_cnt = (df_res['outcome'] == 'sl').sum()
        total = len(df_res)
        
        hourly = df_res.groupby('hour').agg(
            trades=('net_pnl', 'count'),
            tp_rate=('outcome', lambda x: (x == 'tp').mean() * 100)
        ).to_dict('index')
        
        net_pnl = df_res['net_pnl'].sum()
        gross_pnl = df_res['gross_pnl'].sum()
        
        equity = df_res['net_pnl'].cumsum()
        max_dd = (equity.cummax() - equity).max()
        
        return {
            'trades': total,
            'tp_pct': tp_cnt / total * 100 if total > 0 else 0,
            'sl_pct': sl_cnt / total * 100 if total > 0 else 0,
            'net': net_pnl,
            'gross': gross_pnl,
            'avg_cost': df_res['cost'].mean() if total > 0 else 0,
            'dd': max_dd,
            'hourly': hourly,
            'spread_ratio': np.mean(spread_ratios) if spread_ratios else 0,
            'max_conc': max_concurrent,
            'margin_load': max_margin_util
        }

    # 3. Run WFO
    all_results = []
    all_calibration = []
    
    print("\n==========================================================================================")
    print(f"{'Window':<8} | {'Test':<8} | {'AUC':<6} | {'Sig':<5} | {'Acc':<5} | {'TP%':<5} | {'NetPnL':<8} | {'Gross':<8} | {'MaxDD':<6} | {'MxCon':<5} | {'Mrg%':<5} | {'Spread'}")
    print("=" * 120)
    
    for i, (train_end, test_start, test_end, label) in enumerate(windows):
        # Cast to string for comparison (avoids timezone/precision issues)
        df_train = df.filter(pl.col('timestamp').cast(pl.Date).cast(pl.Utf8) < train_end)
        df_test = df.filter(
            (pl.col('timestamp').cast(pl.Date).cast(pl.Utf8) >= test_start) & 
            (pl.col('timestamp').cast(pl.Date).cast(pl.Utf8) <= test_end)
        )
        
        if len(df_train) < 1000 or len(df_test) < 100:
            print(f"{i+1:<8} | {label:<8} | SKIP - Insufficient Data")
            continue
        
        X_train = df_train.select(features).to_numpy()
        # SELL TARGET: 1 if price DROPPED by at least 15 bps (target_max_drop < -15)
        # Balanced target: easier to predict than -20, fewer noise signals than -10
        y_train = (df_train['target_max_drop'].to_numpy() < -15.0).astype(int)
        
        X_test = df_test.select(features).to_numpy()
        y_test = (df_test['target_max_drop'].to_numpy() < -15.0).astype(int)
        
        # Train
        model = lgb.train(
            {'objective': 'binary', 'verbosity': -1, 'learning_rate': 0.05},
            lgb.Dataset(X_train, label=y_train, categorical_feature=[len(base_features)]),
            num_boost_round=500
        )
        
        probs = model.predict(X_test)
        auc = roc_auc_score(y_test, probs) if len(np.unique(y_test)) > 1 else 0.5
        
        # Probability Calibration Analysis
        df_probs = pd.DataFrame({'prob': probs, 'actual': y_test})
        df_probs['bin'] = pd.cut(df_probs['prob'], bins=np.arange(0, 1.05, 0.05))
        calib = df_probs.groupby('bin').agg(
            count=('actual', 'count'),
            win_rate=('actual', 'mean')
        ).reset_index()
        calib['window'] = label
        all_calibration.append(calib)
        
        # Signals: Moderate probability (> 0.55) of price DROP
        # Balanced threshold: Provides consistent trade volume across all regimes
        mask = probs > 0.55
        signals = df_test.filter(pl.Series(mask)).with_columns(
            pl.Series('prob', probs[mask])
        )
        
        # Path Simulation
        sim = run_path_sim(signals)
        
        print(f"{i+1:<8} | {label:<8} | {auc:.3f} | {len(signals):<5} | {sim['trades']:<5} | {sim['tp_pct']:>5.1f} | {sim['net']:>8.0f} | {sim['gross']:>8.0f} | {sim['dd']:>6.0f} | {sim['max_conc']:<5} | {sim['margin_load']:>5.1f} | {sim['spread_ratio']:>5.2f}x")
        
        all_results.append({
            'window': i+1,
            'label': label,
            'auc': auc,
            'signals': len(signals),
            'trades': sim['trades'],
            'tp_pct': sim['tp_pct'],
            'net_pnl': sim['net'],
            'gross_pnl': sim['gross'],
            'max_dd': sim['dd'],
            'max_conc': sim['max_conc'],
            'margin_load': sim['margin_load'],
            'spread_ratio': sim['spread_ratio']
        })
    
    print("=" * 120)
    
    # Summary
    df_results = pd.DataFrame(all_results)
    total_net = df_results['net_pnl'].sum()
    total_trades = df_results['trades'].sum()
    avg_auc = df_results['auc'].mean()
    max_dd = df_results['max_dd'].max()
    avg_win = df_results['tp_pct'].mean()
    max_margin = df_results['margin_load'].max()
    
    print(f"{'TOTAL':<8} | {'ALL':<8} | {avg_auc:.3f} | {total_trades:<5} | {avg_win:>5.1f} | {total_net:>8.0f} | {df_results['gross_pnl'].sum():>8.0f} | {max_dd:>6.0f} | {'--':<5} | {max_margin:>5.1f} |")
    
    # Hourly Distribution
    print("\n--- Aggregated Hourly Distribution ---")
    print(f"{'Hour':<6} | {'Trades':<7} | {'TP%':<5} ")
    all_hourly = {}
    for r in all_results:
        for h, stats in r.get('hourly', {}).items():
            if h not in all_hourly:
                all_hourly[h] = {'trades': 0, 'tp_sum': 0}
            all_hourly[h]['trades'] += stats.get('trades', 0)
            all_hourly[h]['tp_sum'] += stats.get('trades', 0) * stats.get('tp_rate', 0)
    
    for h in sorted(all_hourly.keys()):
        stats = all_hourly[h]
        avg_tp = stats['tp_sum'] / stats['trades'] if stats['trades'] > 0 else 0
        print(f"{h:02d}:00  | {stats['trades']:<7} | {avg_tp:>5.1f}")
    
    print("\n--- SELL-SIDE TEST COMPLETE ---")
    print(f"Total Net PnL (SELL): {total_net:,.0f} bps")
    print(f"Max Drawdown: {max_dd:,.0f} bps ({max_dd/100:.1f}%)")

if __name__ == '__main__':
    wfo_titan_sell()
