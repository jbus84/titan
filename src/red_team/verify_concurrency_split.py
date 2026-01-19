
import sys
import os
import glob
import polars as pl
import pandas as pd
import numpy as np
import lightgbm as lgb
from datetime import datetime, timezone, timedelta

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src/analysis')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src/ftmo')))

import titan_config as cfg
import ftmo_config as ftmo_cfg
from ftmo_sim import precompute_trade_outcomes

# Override TICK_ROOT to local data directory
cfg.TICK_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../data'))

def verify_concurrency_split():
    print("=== Concurrency Verification Split (Buy/Sell) ===")
    
    # 1. Load Data & Generate Signals (Copy of Train Target 10 Logic)
    # Ideally we'd load saved signals, but let's regenerate for correctness
    data_dir = os.path.join(os.path.dirname(__file__), '../../data')
    features_dir = os.path.join(data_dir, 'ml/features_ohlc')
    feature_files = glob.glob(os.path.join(features_dir, '*.parquet'))
    
    feature_cols = ['vol_1h', 'vol_4h', 'vol_24h', 'roc_1h', 'roc_4h', 'rsi_14', 'dist_sma50', 'dist_sma200', 'rv_15m', 'range_1h', 'atr_14']

    print("Loading Data/Features...")
    all_dfs = []
    for f in feature_files:
        pair = os.path.basename(f).replace('_ohlc.parquet', '')
        if pair not in ftmo_cfg.SYMBOLS: continue
        try:
            df = pl.read_parquet(f).with_columns(pl.lit(pair).alias('pair'))
            all_dfs.append(df)
        except: pass
    full_df = pl.concat(all_dfs, how='diagonal').sort('timestamp')

    print("Calculating Targets...")
    full_df = full_df.with_columns([
        pl.col('high').rolling_max(16).shift(-16).over('pair').alias('fwd_high'),
        pl.col('low').rolling_min(16).shift(-16).over('pair').alias('fwd_low')
    ]).with_columns([
        ((pl.col('fwd_high') - pl.col('close')) / pl.col('close') * 10000).alias('target_gain'),
        ((pl.col('fwd_low') - pl.col('close')) / pl.col('close') * 10000).alias('target_drop')
    ]).filter(pl.col('target_gain').is_not_null())
    
    test_start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    train_pl = full_df.filter(pl.col('timestamp') < test_start)
    test_pl = full_df.filter(pl.col('timestamp') >= test_start)
    
    # Train Models (10/10)
    print("Training Models (10/10)...")
    pdf_train = train_pl.to_pandas()
    # Dynamic Feature Selection
    available_cols = [c for c in feature_cols if c in pdf_train.columns]
    print(f"Using {len(available_cols)} features: {available_cols}")
    X_train = pdf_train[available_cols].fillna(0)
    y_buy = (pdf_train['target_gain'] >= 10.0).astype(int)
    y_sell = (pdf_train['target_drop'] <= -10.0).astype(int)
    
    m_buy = lgb.LGBMClassifier(**cfg.LGB_PARAMS, verbose=-1).fit(X_train, y_buy)
    m_sell = lgb.LGBMClassifier(**cfg.LGB_PARAMS, verbose=-1).fit(X_train, y_sell)
    
    # Predict
    print("Generating Predictions...")
    pdf_test = test_pl.to_pandas()
    X_test = pdf_test[available_cols].fillna(0)
    pdf_test['prob_buy'] = m_buy.predict_proba(X_test)[:, 1]
    pdf_test['prob_sell'] = m_sell.predict_proba(X_test)[:, 1]
    
    thresh = 0.65
    trades_b = pdf_test[pdf_test['prob_buy'] >= thresh].copy()
    trades_b['side'] = 'BUY'
    trades_s = pdf_test[pdf_test['prob_sell'] >= thresh].copy()
    trades_s['side'] = 'SELL'
    trades = pd.concat([trades_b, trades_s]).sort_values('timestamp')
    print(f"Generated {len(trades)} raw signals.")
    
    # Prep candidates
    cands = []
    for i, row in trades.iterrows():
        cands.append({
            'time': row['timestamp'],
            'pair': row['pair'].lower(),
            'type': row['side'],
            'price': row['close'],
            'tp': 10.0,
            'sl': 40.0,
            'yyyymm': row['timestamp'].strftime('%Y%m')
        })
        
    print("Pre-computing Trade Outcomes (this takes ~1 min)...")
    cands = precompute_trade_outcomes(cands)
    
    # 2. Apply Concurrency Filter
    print("\n--- Applying Realistic Concurrency Filter (1 Trade Per Pair) ---")
    
    processed_cands = [c for c in cands if 'sim_exit_time' in c]
    processed_cands.sort(key=lambda x: x['time'])
    print(f"Executed Candidates (Valid Ticks): {len(processed_cands)}")
    
    final_trades = []
    pair_avail = {} # pair -> available_datetime_utc
    
    for c in processed_cands:
        p = c['pair'] 
        entry = c['time']
        
        # Check availability
        # Initialize
        if p not in pair_avail:
            # Initialize with past time (aware)
            pair_avail[p] = entry - timedelta(seconds=1) 
            
        next_avail = pair_avail[p]
        
        # Ensure TZ consistency
        if entry.tzinfo is None and next_avail.tzinfo is not None:
            entry = entry.replace(tzinfo=timezone.utc)
        elif entry.tzinfo is not None and next_avail.tzinfo is None:
            next_avail = next_avail.replace(tzinfo=timezone.utc)
            
        if entry >= next_avail:
            # TAKE THE TRADE
            final_trades.append(c)
            # Update availability to EXIT TIME
            exit_time = c['sim_exit_time']
            # Add small buffer? e.g. 1 second.
            pair_avail[p] = exit_time
        else:
            # SKIP (Already in trade)
            pass
            
    print(f"Filtered Trades: {len(final_trades)} (Reduction: {(1 - len(final_trades)/len(processed_cands))*100:.1f}%)")
    
    # 3. Calculate Detailed Metrics
    print("\n--- Detailed Trade Statistics (Buy vs Sell) ---")
    
    stats = {
        'BUY': {'count': 0, 'wins': 0, 'losses': 0, 'win_pnl': 0.0, 'loss_pnl': 0.0},
        'SELL': {'count': 0, 'wins': 0, 'losses': 0, 'win_pnl': 0.0, 'loss_pnl': 0.0}
    }
    
    total_pnl = 0
    monthly_stats = {}

    for r in final_trades:
        gross = r['gross_pnl_bps']
        costs = 0.5 + r.get('exit_spread_bps', 0.0)
        net = gross - costs
        total_pnl += net
        
        side = r['type']
        s = stats[side]
        s['count'] += 1
        
        if net > 0:
            s['wins'] += 1
            s['win_pnl'] += net
        else:
            s['losses'] += 1
            s['loss_pnl'] += net

        # Monthly aggregation
        m = r['time'].strftime('%Y-%m')
        if m not in monthly_stats: 
            monthly_stats[m] = {'buy': 0, 'sell': 0, 'total': 0}
            
        monthly_stats[m]['total'] += net
        if side == 'BUY':
            monthly_stats[m]['buy'] += net
        else:
            monthly_stats[m]['sell'] += net

    # Calculate Means
    for side in ['BUY', 'SELL']:
        s = stats[side]
        s['mean_win'] = s['win_pnl'] / s['wins'] if s['wins'] > 0 else 0
        s['mean_loss'] = s['loss_pnl'] / s['losses'] if s['losses'] > 0 else 0
        s['win_rate'] = (s['wins'] / s['count'] * 100) if s['count'] > 0 else 0

    # Print Detailed Table
    print(f"{'Side':<5} | {'Trades':<8} | {'Win Rate':<8} | {'Wins':<6} | {'Losses':<6} | {'Mean Win':<10} | {'Mean Loss':<10} | {'Total PnL':<10}")
    print("-" * 85)
    
    for side in ['BUY', 'SELL']:
        s = stats[side]
        print(f"{side:<5} | {s['count']:<8} | {s['win_rate']:<6.1f}% | {s['wins']:<6} | {s['losses']:<6} | {s['mean_win']:<10.1f} | {s['mean_loss']:<10.1f} | {s['win_pnl'] + s['loss_pnl']:<10.0f}")
        
    print("-" * 85)
    print(f"TOTAL REALISTIC PnL: {total_pnl:.0f} BPS")
    
    print("\n--- Realistic Monthly PnL Split (Target 10/10) ---")
    print(f"{'Month':<10} | {'Buy PnL':<10} | {'Sell PnL':<10} | {'Total PnL':<10} | {'Bias':<10}")
    print("-" * 65)
    
    for m in sorted(monthly_stats.keys()):
        s = monthly_stats[m]
        
        if s['buy'] > 0 and s['sell'] > 0: bias = "Balanced"
        elif s['buy'] > 0 and s['sell'] < 0: bias = "Long Only"
        elif s['sell'] > 0 and s['buy'] < 0: bias = "Short Only"
        else: bias = "Both Loss"
        
        print(f"{m:<10} | {s['buy']:<10.0f} | {s['sell']:<10.0f} | {s['total']:<10.0f} | {bias:<10}")
        
    print("-" * 65)

if __name__ == "__main__":
    verify_concurrency_split()
