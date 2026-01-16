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
    """
    print("=== Titan Walk-Forward Optimization ===")
    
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
    def run_path_sim(signals_df):
        """Run tick-by-tick path simulation for a set of signals."""
        if len(signals_df) == 0:
            return {'trades': 0, 'tp_pct': 0, 'sl_pct': 0, 'net': 0, 'dd': 0, 'hourly': {}, 'spread_ratio': 0}
        
        signals = signals_df.with_columns(pl.col('timestamp').dt.strftime('%Y%m').alias('yyyymm'))
        groups = signals.select(['pair', 'yyyymm']).unique()
        
        results = []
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
                    
                    tp_price = entry_price * (1 + tp_bps / 10000)
                    sl_price = entry_price * (1 + sl_bps / 10000)
                    expiry_time = entry_time + timedelta(hours=4)
                    end_idx = min(tick_ts.search_sorted(expiry_time), idx + 50000, len(ticks))
                    
                    outcome, pnl = 'timeout', sig['fwd_ret']
                    
                    for i in range(idx, end_idx):
                        mid = tick_mid[i]
                        if mid >= tp_price:
                            outcome, pnl = 'tp', tp_bps
                            break
                        elif mid <= sl_price:
                            outcome, pnl = 'sl', sl_bps
                            break
                    
                    results.append({'hour': hour, 'outcome': outcome, 'pnl': pnl})
            except: pass
        
        if len(results) == 0:
            return {'trades': 0, 'tp_pct': 0, 'sl_pct': 0, 'net': 0, 'dd': 0, 'hourly': {}, 'spread_ratio': 0}
        
        df_res = pd.DataFrame(results)
        tp_cnt = (df_res['outcome'] == 'tp').sum()
        sl_cnt = (df_res['outcome'] == 'sl').sum()
        net = df_res['pnl'].sum()
        cum = np.cumsum(df_res['pnl'].values)
        dd = np.max(np.maximum.accumulate(cum) - cum) if len(cum) > 0 else 0
        
        # Hourly breakdown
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
            'dd': dd,
            'hourly': hourly,
            'spread_ratio': np.mean(spread_ratios) if spread_ratios else 0
        }
    
    # 4. Run WFO
    print("\n" + "="*90)
    print(f"{'Window':<8} | {'Test':<8} | {'AUC':<6} | {'Signals':<7} | {'TP%':<6} | {'SL%':<6} | {'Net PnL':<8} | {'MaxDD':<6} | {'Spread':<6}")
    print("="*90)
    
    all_results = []
    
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
        
        # Signals
        mask = probs > 0.7
        signals = df_test.filter(pl.Series(mask))
        
        # Path Simulation
        sim = run_path_sim(signals)
        
        print(f"{i+1:<8} | {label:<8} | {auc:.3f} | {sim['trades']:<7} | {sim['tp_pct']:>5.1f} | {sim['sl_pct']:>5.1f} | {sim['net']:>8.0f} | {sim['dd']:>6.0f} | {sim['spread_ratio']:>5.2f}x")
        
        all_results.append({
            'window': i+1,
            'label': label,
            'auc': auc,
            'trades': sim['trades'],
            'tp_pct': sim['tp_pct'],
            'sl_pct': sim['sl_pct'],
            'net': sim['net'],
            'dd': sim['dd'],
            'spread_ratio': sim['spread_ratio'],
            'hourly': sim['hourly']
        })
    
    # 5. Summary
    print("="*90)
    total_trades = sum(r['trades'] for r in all_results)
    total_net = sum(r['net'] for r in all_results)
    avg_auc = np.mean([r['auc'] for r in all_results])
    avg_tp = np.mean([r['tp_pct'] for r in all_results if r['trades'] > 0])
    max_dd = max(r['dd'] for r in all_results) if all_results else 0
    
    print(f"{'TOTAL':<8} | {'ALL':<8} | {avg_auc:.3f} | {total_trades:<7} | {avg_tp:>5.1f} | {'--':<6} | {total_net:>8.0f} | {max_dd:>6.0f}")
    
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

if __name__ == "__main__":
    wfo_titan()
