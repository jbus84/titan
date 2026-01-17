import polars as pl
import lightgbm as lgb
import numpy as np
import os
import glob
from datetime import timedelta, datetime
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score
import pandas as pd

def wfo_titan():
    """
    Walk-Forward Optimization for Titan Strategy.
    13 windows: Train on expanding data, test on next 6 months.
    Walk-Forward Optimization for Titan Strategy.
    13 windows: Train on expanding data, test on next 6 months.
    Now includes FTMO-based spread and commission costs.
    Also tracks Concurrency and Margin Load (1:30 Leverage).
    """
    print("=== Titan Walk-Forward Optimization (FTMO Swing 1:30) ===")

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
        # Convert pips to price diff (approximate, assuming JPY is 0.01 and others 0.0001)
        # Actually, simpler: Spread in pips / Price * 10000 = Spread in BPS
        # But we need pip scalar.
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
    
    # Features (Final Set + Lags)
    base_features = ['vol_24h', 'vol_4h', 'vol_1h', 'rsi_14', 'roc_1h', 'roc_4h', 
                     'dist_sma50', 'dist_sma200', 'stoch_24h', 'rv_15m', 'spread_avg', 'tick_count']
    context = ['pair_id', 'hour', 'dow']
    lagged_cols = [f'{feat}_lag{lag}' for feat in lag_features for lag in lags]
    
    features = base_features + context + lagged_cols
    print(f"Total Features: {len(features)}")
    
    # 2. Define WFO Windows
    # Train end dates (inclusive), Test H1 (Jan-Jun) or H2 (Jul-Dec)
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
    
    # 3. Path Simulation Function
    MAX_CONCURRENT = 20
    # MAX_CURRENCY_EXPOSURE = 5  # Removed Hard Cap
    DAILY_DD_LIMIT_BPS = 500   # 5%
    MAX_DD_LIMIT_BPS = 1000    # 10%
    
    # Execution Settings
    EXECUTION_MODE = 'LIMIT' # 'MARKET' or 'LIMIT'
    FILL_RATE = 0.95         # 95% Fill Rate on Limit Orders

    def run_path_sim(signals_df):
        """
        Run global chronological path simulation with FTMO Risk Constraints.
        - Concurrency Limit: 20
        - Daily DD Limit: 5% (Circuit Breaker)
        - Max DD Limit: 10%
        """
        if len(signals_df) == 0:
            return {
                'trades': 0, 'tp_pct': 0, 'sl_pct': 0, 'net': 0, 
                'gross': 0, 'avg_cost': 0, 'dd': 0, 'hourly': {}, 'spread_ratio': 0,
                'max_conc': 0, 'margin_load': 0
            }
        
        # 1. Flatten all signals into a single chronological queue
        queue = []
        # Pre-load ticks is tricky. We will use a TickLoader helper or just load all relevant files.
        # Since this is WFO, memory might be okay. Let's load tick stats or assume instant execution 
        # for concurrency check, but we need outcomes.
        #
        # OPTIMIZATION:
        # We process 'signals_df' which already has 'fwd_ret'. 
        # But we need 'exit_time' to know when a slot frees up.
        # We previously calculated 'exit_time' per trade.
        # We must CALCULATE exit_time for all candidates FIRST, assuming they are taken.
        # Then we run the chron loop to ACCEPT/REJECT based on concurrency.
        
        # A. Calculate Potential Outcome for ALL signals (Assumption: Execution is independent of Portfolio)
        # We need to iterate pairs again to get tick outcomes.
        
        signals = signals_df.with_columns(pl.col('timestamp').dt.strftime('%Y%m').alias('yyyymm'))
        groups = signals.select(['pair', 'yyyymm']).unique()
        
        candidates = [] # List of dicts
        
        spread_ratios = []
        tp_bps, sl_bps = 20.0, -30.0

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
                    
                    # Race
                    tp_price = entry_price * (1 + tp_bps / 10000)
                    sl_price = entry_price * (1 + sl_bps / 10000)
                    expiry_time = entry_time + timedelta(hours=4)
                    end_idx = min(tick_ts.search_sorted(expiry_time), idx + 50000, len(ticks))
                    
                    outcome, pnl = 'timeout', sig['fwd_ret']
                    exit_time = expiry_time
                    
                    for i in range(idx, end_idx):
                        mid = tick_mid[i]
                        if mid >= tp_price:
                            outcome, pnl = 'tp', tp_bps
                            exit_time = tick_ts[i]
                            break
                        elif mid <= sl_price:
                            outcome, pnl = 'sl', sl_bps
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
                        'prob': sig['prob']  # Model probability
                    })
            except: pass

        # 2. Chronological Simulation (Portfolio Manager)
        # Sort by Entry Time
        candidates.sort(key=lambda x: x['entry_time'])
        
        accepted_trades = []
        active_trades = [] # Heap of (exit_time, trade_id) or just list
        max_concurrent = 0
        
        # Daily PnL Tracking
        daily_pnl = {} # Date -> PnL
        equity_curve = [0.0]
        current_equity = 0.0
        current_margin_util = 0.0
        max_margin_util = 0.0
        
        # Exposure Tracking
        curr_exposure = {} # 'USD': 3, 'EUR': 1
        
        # Sort events: (time, type, trade_idx)
        # Types: 0=EntryCandidate, 1=Exit
        
        # Simpler Loop: Iterate candidates
        # On candidate C:
        #   1. Clean active_trades where exit_time <= C.entry_time
        #   2. Check Constraints
        #      - Concurrency < 20
        #      - Daily Drawdown < 5% (Check daily_pnl[today])
        #      - Max Drawdown < 10%
        #   3. If Pass: Add to active_trades, Add to accepted_trades
        #   4. Update Daily PnL at EXIT time (approx) or realize PnL at exit.
        
        import heapq
        exit_heap = [] # (exit_time, net_pnl, day_str)
        
        for cand in candidates:
            entry_time = cand['entry_time']
            outcome = cand['outcome']
            pnl = cand['gross_pnl']
            
            # --- 0. Fill Rate Simulation (Limit Orders) ---
            if EXECUTION_MODE == 'LIMIT':
                if np.random.random() > FILL_RATE:
                    continue # MISSED FILL (Simulating price moving away)
            
            # --- 0.5 Cost Calculation (Limit vs Market) ---
            pair = cand['pair']
            if 'c' not in cand:
                print(f"DEBUG: Missing 'c' in cand: {cand.keys()}")
                entry_price = 1.0
            else:
                entry_price = cand['c']
            
            full_spread_cost = get_ftmo_cost(pair, entry_price) # Spread + Comm
            spread_part = full_spread_cost - COMMISSION_BPS
            
            if EXECUTION_MODE == 'LIMIT':
                if outcome == 'tp':
                    trade_cost = COMMISSION_BPS # Save Entry & TP Spread
                else:
                    trade_cost = (spread_part * 0.5) + COMMISSION_BPS # Save Entry Spread
            else:
                trade_cost = full_spread_cost
                
            # Apply Cost to PnL
            cand['cost'] = trade_cost
            cand['net_pnl'] = pnl - trade_cost
            
            day_str = entry_time.strftime('%Y-%m-%d')
            
            # 1. Process Exits (free up slots and realize PnL)
            while exit_heap and exit_heap[0][0] <= entry_time:
                et, pnl, d_str, ex_pair, m_used = heapq.heappop(exit_heap)
                
                # Update Exposure (Decrement)
                base, quote = ex_pair[:3], ex_pair[3:]
                curr_exposure[base] = max(0, curr_exposure.get(base, 0) - 1)
                curr_exposure[quote] = max(0, curr_exposure.get(quote, 0) - 1)
                
                # Update Margin
                current_margin_util -= m_used
                if current_margin_util < 0.001: current_margin_util = 0.0 # Float fix
                
                # Realize PnL
                current_equity += pnl
                daily_pnl[d_str] = daily_pnl.get(d_str, 0) + pnl
                equity_curve.append(current_equity)
            
            # 2. Calculate Current Metrics
            current_conc = len(exit_heap)
            max_concurrent = max(max_concurrent, current_conc)
            
            # 3. Check Constraints
            
            # A. Concurrency Limit (Global Slots)
            if current_conc >= MAX_CONCURRENT:
                continue # REJECT: Portfolio Full (Still Hard Cap on slots)
            
            pair = cand['pair']  # Needed for exit heap
                
            # B. Probability-Based Position Sizing (Kelly-Lite)
            # Size = max(0.25, min(1.0, (prob * 2) - 1))
            # 50% prob -> 0.0 (use min 0.25), 75% -> 0.5, 90% -> 0.8
            prob = cand.get('prob', 0.7)  # Default to 0.7 if missing
            size = max(0.25, min(1.0, (prob * 2) - 1))
                
            margin_impact = 3.33 * size
            
            # Check Margin Limit (100% Equity)
            if current_margin_util + margin_impact > 100.0:
                continue # REJECT: Margin Call Risk
                
            # C. Max Drawdown (10%)
            # Max Equity - Cur Equity > 1000 bps
            peak_equity = max(equity_curve)
            drawdown = peak_equity - current_equity
            if drawdown > MAX_DD_LIMIT_BPS:
                continue # REJECT: Max DD Limit Hit
                
            # D. Daily Drawdown (5%)
            current_daily_loss = daily_pnl.get(day_str, 0)
            if current_daily_loss < -DAILY_DD_LIMIT_BPS:
                continue # REJECT: Daily Loss Limit Hit
            
            # 4. Accept Trade
            # Apply Sizing to PnL
            cand['net_pnl'] *= size
            cand['gross_pnl'] *= size
            cand['cost'] *= size # Cost scales with size
            cand['size'] = size
            
            accepted_trades.append(cand)
            heapq.heappush(exit_heap, (cand['exit_time'], cand['net_pnl'], day_str, pair, margin_impact))
            
            # Update Margin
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
        net = df_res['net_pnl'].sum()
        gross = df_res['gross_pnl'].sum()
        avg_cost = df_res['cost'].mean()
        
        # Recalculate Drawdown from accepted trades chronology
        pnl_series = df_res.sort_values('exit_time')['net_pnl'].values
        cum = np.cumsum(pnl_series)
        dd = np.max(np.maximum.accumulate(cum) - cum) if len(cum) > 0 else 0
        
        # Margin Load (Use tracked max)
        margin_load = max_margin_util
        
        hourly = {}
        for h in range(24):
            subset = df_res[df_res['hour'] == h]
            if len(subset) > 0:
                hourly[h] = {'trades': len(subset), 'tp_pct': (subset['outcome']=='tp').mean()*100}
        
        return {
            'trades': len(df_res),
            'tp_pct': tp_cnt / len(df_res) * 100,
            'sl_pct': sl_cnt / len(df_res) * 100,
            'net': net,
            'gross': gross,
            'avg_cost': avg_cost,
            'dd': dd,
            'max_conc': max_concurrent,
            'margin_load': margin_load,
            'hourly': hourly,
            'spread_ratio': np.mean(spread_ratios) if spread_ratios else 0
        }
    
    # 4. Run WFO
    print("\n" + "="*90)
    print(f"{'Window':<8} | {'Test':<8} | {'AUC':<6} | {'Sig':<5} | {'Acc':<5} | {'TP%':<5} | {'NetPnL':<8} | {'Gross':<8} | {'MaxDD':<6} | {'MxCon':<5} | {'Mrg%':<5} | {'Spread':<6}")
    print("="*120)
     
    all_results = []
    all_calibration = []
    
    for i, (train_end, test_start, test_end, label) in enumerate(windows):
        train_end_dt = pl.lit(datetime.strptime(train_end, '%Y-%m-%d')).cast(pl.Datetime('ns', 'UTC'))
        test_start_dt = pl.lit(datetime.strptime(test_start, '%Y-%m-%d')).cast(pl.Datetime('ns', 'UTC'))
        test_end_dt = pl.lit(datetime.strptime(test_end, '%Y-%m-%d')).cast(pl.Datetime('ns', 'UTC'))
        
        # Filter Train/Test
        df_train = df.filter(pl.col('timestamp') <= train_end_dt)
        df_test = df.filter((pl.col('timestamp') >= test_start_dt) & (pl.col('timestamp') <= test_end_dt))
        
        if len(df_train) < 1000 or len(df_test) < 100:
            print(f"{i+1:<8} | {label:<8} | SKIP - Insufficient Data")
            continue
        
        # Train
        X_train = df_train.select(features).to_numpy()
        y_train = (df_train['target_max_gain'] > 20.0).to_numpy().astype(int)
        
        X_test = df_test.select(features).to_numpy()
        y_test = (df_test['target_max_gain'] > 20.0).to_numpy().astype(int)
        
        model = lgb.train(
            {'objective': 'binary', 'verbosity': -1, 'learning_rate': 0.05},
            lgb.Dataset(X_train, label=y_train, categorical_feature=[len(base_features)]),
            num_boost_round=500
        )
        
        probs = model.predict(X_test)
        auc = roc_auc_score(y_test, probs) if len(np.unique(y_test)) > 1 else 0.5
        
        # --- Probability Calibration Analysis ---
        df_probs = pd.DataFrame({'prob': probs, 'actual': y_test})
        df_probs['bin'] = pd.cut(df_probs['prob'], bins=np.arange(0, 1.05, 0.05))
        calib = df_probs.groupby('bin').agg(
            count=('actual', 'count'),
            win_rate=('actual', 'mean')
        ).reset_index()
        calib['window'] = label
        all_calibration.append(calib)
        
        # Signals
        mask = probs > 0.7
        signals = df_test.filter(pl.Series(mask)).with_columns(
            pl.Series('prob', probs[mask])  # Add probability column
        )
        
        # Path Simulation
        sim = run_path_sim(signals)
        
        print(f"{i+1:<8} | {label:<8} | {auc:.3f} | {len(signals):<5} | {sim['trades']:<5} | {sim['tp_pct']:>5.1f} | {sim['net']:>8.0f} | {sim['gross']:>8.0f} | {sim['dd']:>6.0f} | {sim['max_conc']:<5} | {sim['margin_load']:>5.1f} | {sim['spread_ratio']:>5.2f}x")
        
        all_results.append({
            'window': i+1,
            'label': label,
            'auc': auc,
            'trades': sim['trades'],
            'tp_pct': sim['tp_pct'],
            'sl_pct': sim['sl_pct'],
            'net': sim['net'],
            'gross': sim['gross'],
            'max_conc': sim['max_conc'],
            'margin_load': sim['margin_load'],
            'dd': sim['dd'],
            'spread_ratio': sim['spread_ratio'],
            'hourly': sim['hourly']
        })
    
    # 5. Summary
    print("="*90)
    total_trades = sum(r['trades'] for r in all_results)
    total_net = sum(r['net'] for r in all_results)
    total_gross = sum(r['gross'] for r in all_results)
    avg_auc = np.mean([r['auc'] for r in all_results])
    avg_tp = np.mean([r['tp_pct'] for r in all_results if r['trades'] > 0])
    max_dd = max(r['dd'] for r in all_results) if all_results else 0
    max_margin = max(r['margin_load'] for r in all_results) if all_results else 0
    
    print(f"{'TOTAL':<8} | {'ALL':<8} | {avg_auc:.3f} | {total_trades:<5} | {avg_tp:>5.1f} | {total_net:>8.0f} | {total_gross:>8.0f} | {max_dd:>6.0f} | {'--':<5} | {max_margin:>5.1f} |")
    
    # 6. Hourly Summary (Aggregate)
    print("\n--- Aggregated Hourly Distribution ---")
    hourly_agg = {}
    for r in all_results:
        for h, stats in r['hourly'].items():
            if h not in hourly_agg:
                hourly_agg[h] = {'trades': 0, 'tp_sum': 0}
            hourly_agg[h]['trades'] += stats['trades']
            hourly_agg[h]['tp_sum'] += stats['tp_pct'] * stats['trades']
    
    print(f"{'Hour':<6} | {'Trades':<7} | {'TP%':<6}")
    for h in sorted(hourly_agg.keys()):
        trades = hourly_agg[h]['trades']
        tp = hourly_agg[h]['tp_sum'] / trades if trades > 0 else 0
        print(f"{h:02d}:00  | {trades:<7} | {tp:>5.1f}")
        
    # 7. Probability Sweet Spot Analysis
    print("\n--- Probability Calibration (Aggregated) ---")
    total_calib = pd.concat(all_calibration).groupby('bin').agg(
        total_trades=('count', 'sum'),
        avg_win_rate=('win_rate', 'mean') # Weighted avg would be better
    ).reset_index()
    
    # Correct Weighted Average
    full_calib_df = pd.concat([df for df in all_calibration]) if all_calibration else pd.DataFrame()
    if not full_calib_df.empty:
        # Sum counts per bin
        agg = full_calib_df.groupby('bin', observed=False).agg({'count': 'sum'}).reset_index()
        # To get true win rate, we need sum(actual) / sum(count). But we only stored mean.
        # Approximation: Just print the accumulated bins if we saved them right.
        # Let's just print the raw breakdown from the loop if enabled, or simpler:
        # We collected `count` and `mean`. 
        # Weighted Mean = Sum(mean * count) / Sum(count)
        
        full_calib_df['wins'] = full_calib_df['count'] * full_calib_df['win_rate']
        agg_final = full_calib_df.groupby('bin', observed=False).agg({'count': 'sum', 'wins': 'sum'}).reset_index()
        agg_final['win_rate'] = agg_final['wins'] / agg_final['count']
        
        print(f"{'Prob Range':<15} | {'Count':<8} | {'Win Rate':<8}")
        for _, row in agg_final.iterrows():
            if row['count'] > 0:
                print(f"{str(row['bin']):<15} | {int(row['count']):<8} | {row['win_rate']*100:>7.1f}%")

if __name__ == "__main__":
    wfo_titan()
