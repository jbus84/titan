"""
SELL-Side Comprehensive Threshold Evaluation
=============================================
Tests different:
1. Probability thresholds (0.5, 0.55, 0.6, 0.65, 0.7)
2. Target definitions (drop -10, -15, -20 bps to count as "win")
3. TP/SL combinations
Across ALL windows, not just the best one.
"""

import polars as pl
import lightgbm as lgb
import numpy as np
import os
import glob
from datetime import timedelta
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score
import pandas as pd

def comprehensive_sell_eval():
    print("=== SELL-Side Comprehensive Threshold Evaluation ===\n")
    
    tick_root = '/Users/danielfisher/repositories/forex-directional-forecasting/data/tick'
    
    # Load Data
    print("Loading data...")
    df_ohlc = pl.concat([pl.read_parquet(f) for f in glob.glob('data/ml/features_ohlc/*.parquet')])
    df_micro = pl.concat([pl.read_parquet(f) for f in glob.glob('data/ml/features_micro/*.parquet')])
    df = df_ohlc.join(df_micro, on=['timestamp', 'pair'], how='inner').drop_nulls()
    
    EXCLUDE_PAIRS = ['USDCHF', 'EURCHF', 'AUDNZD']
    df = df.filter(~pl.col('pair').is_in(EXCLUDE_PAIRS))
    
    le = LabelEncoder()
    df = df.with_columns(pl.Series(le.fit_transform(df['pair'].to_numpy())).alias('pair_id'))
    df = df.with_columns([
        pl.col('timestamp').dt.hour().alias('hour'),
        pl.col('timestamp').dt.weekday().alias('dow')
    ])
    
    # Lagged Features
    lag_features = ['vol_24h', 'vol_4h', 'rsi_14', 'roc_1h', 'roc_4h', 'spread_avg', 'rv_15m']
    lags = [1, 4, 16, 32, 48, 96]
    df = df.sort(['pair', 'timestamp'])
    for feat in lag_features:
        for lag in lags:
            df = df.with_columns(
                pl.col(feat).shift(lag).over('pair').alias(f'{feat}_lag{lag}')
            )
    df = df.drop_nulls()
    
    # Calculate multiple target thresholds
    df = df.with_columns(
        pl.col('low').shift(-16).over('pair').alias('fwd_low_16')
    )
    df = df.with_columns(
        ((pl.col('fwd_low_16') - pl.col('close')) / pl.col('close') * 10000).alias('target_max_drop')
    )
    df = df.filter(pl.col('target_max_drop').is_not_null())
    
    base_features = ['vol_24h', 'vol_4h', 'vol_1h', 'rsi_14', 'roc_1h', 'roc_4h', 
                     'dist_sma50', 'dist_sma200', 'stoch_24h', 'rv_15m', 'spread_avg', 'tick_count']
    context = ['pair_id', 'hour', 'dow']
    lagged_cols = [f'{feat}_lag{lag}' for feat in lag_features for lag in lags]
    features = base_features + context + lagged_cols
    
    # Test windows (use a few representative ones)
    windows = [
        ('2018-12-31', '2019-01-01', '2019-06-30', '2019 H1'),  # Normal
        ('2019-12-31', '2020-01-01', '2020-06-30', '2020 H1'),  # COVID crash
        ('2021-12-31', '2022-01-01', '2022-06-30', '2022 H1'),  # Inflation rise
        ('2022-06-30', '2022-07-01', '2022-12-31', '2022 H2'),  # Recovery
        ('2024-06-30', '2024-07-01', '2024-12-31', '2024 H2'),  # Recent
    ]
    
    # Test parameters
    prob_thresholds = [0.50, 0.55, 0.60, 0.65]
    target_drops = [-10, -15, -20]  # What counts as a "winning" short
    
    results = []
    
    print(f"\n{'Target':<8} | {'ProbThr':<8} | {'Window':<10} | {'Signals':<8} | {'AUC':<6}")
    print("=" * 60)
    
    for target_drop in target_drops:
        for prob_thr in prob_thresholds:
            total_signals = 0
            total_auc = 0
            total_wins = 0
            window_count = 0
            
            for train_end, test_start, test_end, label in windows:
                df_train = df.filter(pl.col('timestamp').cast(pl.Date).cast(pl.Utf8) < train_end)
                df_test = df.filter(
                    (pl.col('timestamp').cast(pl.Date).cast(pl.Utf8) >= test_start) & 
                    (pl.col('timestamp').cast(pl.Date).cast(pl.Utf8) <= test_end)
                )
                
                if len(df_train) < 1000 or len(df_test) < 100:
                    continue
                
                X_train = df_train.select(features).to_numpy()
                y_train = (df_train['target_max_drop'].to_numpy() < target_drop).astype(int)
                
                X_test = df_test.select(features).to_numpy()
                y_test = (df_test['target_max_drop'].to_numpy() < target_drop).astype(int)
                
                model = lgb.train(
                    {'objective': 'binary', 'verbosity': -1, 'learning_rate': 0.05},
                    lgb.Dataset(X_train, label=y_train, categorical_feature=[len(base_features)]),
                    num_boost_round=500
                )
                
                probs = model.predict(X_test)
                auc = roc_auc_score(y_test, probs) if len(np.unique(y_test)) > 1 else 0.5
                
                mask = probs > prob_thr
                n_signals = mask.sum()
                
                # Calculate Win Rate for this threshold
                # Win = Target Hit (y_test == 1)
                win_rate = y_test[mask].mean() * 100 if n_signals > 0 else 0.0
                
                print(f"{target_drop:<8} | {prob_thr:<8} | {label:<10} | {n_signals:<8} | {auc:.3f} | {win_rate:.1f}%")
                
                total_signals += n_signals
                total_auc += auc
                total_wins += y_test[mask].sum()
                window_count += 1
            
            if window_count > 0:
                avg_win_rate = (total_wins / total_signals * 100) if total_signals > 0 else 0
                results.append({
                    'target_drop': target_drop,
                    'prob_threshold': prob_thr,
                    'total_signals': total_signals,
                    'avg_auc': total_auc / window_count,
                    'win_rate': avg_win_rate,
                    'signals_per_window': total_signals / window_count
                })
    
    print("\n" + "=" * 80)
    print("\n=== SUMMARY BY CONFIG ===\n")
    df_results = pd.DataFrame(results)
    df_results = df_results.sort_values('total_signals', ascending=False)
    
    print(f"{'Target':<10} | {'ProbThr':<10} | {'TotalSig':<10} | {'AvgAUC':<8} | {'Sig/Win':<10}")
    print("-" * 60)
    for _, row in df_results.iterrows():
        print(f"{row['target_drop']:<10} | {row['prob_threshold']:<10} | {row['total_signals']:<10.0f} | {row['avg_auc']:.3f}   | {row['signals_per_window']:<10.0f}")
    
    # Find best balanced config (good signals + decent AUC)
    df_results['score'] = df_results['avg_auc'] * np.log1p(df_results['total_signals'])
    best = df_results.loc[df_results['score'].idxmax()]
    
    print(f"\n=== RECOMMENDED CONFIG ===")
    print(f"Target Drop: {best['target_drop']} bps")
    print(f"Prob Threshold: {best['prob_threshold']}")
    print(f"Expected Signals/Window: {best['signals_per_window']:.0f}")
    print(f"Average AUC: {best['avg_auc']:.3f}")

if __name__ == '__main__':
    comprehensive_sell_eval()
