
import sys
import os
import glob
import polars as pl
import pandas as pd
import numpy as np
import lightgbm as lgb
from datetime import datetime, timezone

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src/analysis')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src/ftmo')))

import titan_config as cfg
import ftmo_config as ftmo_cfg
from ftmo_sim import precompute_trade_outcomes

# Override TICK_ROOT to local data directory
cfg.TICK_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../data'))

def train_target_10_experiment():
    print("=== Target Alignment Experiment (Buy 10 / Sell 10) ===")
    
    # 1. Load Data
    data_dir = os.path.join(os.path.dirname(__file__), '../../data')
    features_dir = os.path.join(data_dir, 'ml/features_ohlc')
    
    feature_cols = [
        'vol_1h', 'vol_4h', 'vol_24h', 
        'roc_1h', 'roc_4h', 
        'rsi_14', 'dist_sma50', 'dist_sma200',
        'rv_15m', 'range_1h', 'atr_14'
    ]
    
    print("Loading Features...")
    all_dfs = []
    feature_files = glob.glob(os.path.join(features_dir, '*.parquet'))
    
    for f in feature_files:
        pair = os.path.basename(f).replace('_ohlc.parquet', '')
        if pair not in ftmo_cfg.SYMBOLS: continue
        try:
            df = pl.read_parquet(f).with_columns(pl.lit(pair).alias('pair'))
            all_dfs.append(df)
        except: pass
        
    full_df = pl.concat(all_dfs, how='diagonal').sort('timestamp')
    
    # Calc Targets
    full_df = full_df.with_columns([
        pl.col('high').rolling_max(16).shift(-16).over('pair').alias('fwd_high'),
        pl.col('low').rolling_min(16).shift(-16).over('pair').alias('fwd_low')
    ]).with_columns([
        ((pl.col('fwd_high') - pl.col('close')) / pl.col('close') * 10000).alias('target_gain'),
        ((pl.col('fwd_low') - pl.col('close')) / pl.col('close') * 10000).alias('target_drop')
    ]).filter(pl.col('target_gain').is_not_null())
    
    # 2. Train Models
    test_start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    
    train_pl = full_df.filter(pl.col('timestamp') < test_start)
    test_pl = full_df.filter(pl.col('timestamp') >= test_start)
    
    print("\n--- Training Aligned Models ---")
    pdf_train = train_pl.to_pandas()
    use_cols = [c for c in feature_cols if c in pdf_train.columns]
    X_train = pdf_train[use_cols].fillna(0)
    
    # ALIGNED TARGETS (10 pips)
    BUY_TARGET_ALIGNED = 10.0
    SELL_TARGET_ALIGNED = -10.0
    
    print(f"Buy Target: {BUY_TARGET_ALIGNED}")
    print(f"Sell Target: {SELL_TARGET_ALIGNED}")
    
    y_buy = (pdf_train['target_gain'] >= BUY_TARGET_ALIGNED).astype(int)
    y_sell = (pdf_train['target_drop'] <= SELL_TARGET_ALIGNED).astype(int)
    
    m_buy = lgb.LGBMClassifier(**cfg.LGB_PARAMS, verbose=-1).fit(X_train, y_buy)
    m_sell = lgb.LGBMClassifier(**cfg.LGB_PARAMS, verbose=-1).fit(X_train, y_sell)
    
    # 3. Predict
    print("\nGenerating Predictions (2025)...")
    pdf_test = test_pl.to_pandas()
    X_test = pdf_test[use_cols].fillna(0)
    
    pdf_test['prob_buy'] = m_buy.predict_proba(X_test)[:, 1]
    pdf_test['prob_sell'] = m_sell.predict_proba(X_test)[:, 1]
    
    # 4. Filter
    thresh = 0.65
    trades_b = pdf_test[pdf_test['prob_buy'] >= thresh].copy()
    trades_b['side'] = 'BUY'
    
    trades_s = pdf_test[pdf_test['prob_sell'] >= thresh].copy()
    trades_s['side'] = 'SELL'
    
    trades = pd.concat([trades_b, trades_s]).sort_values('timestamp')
    print(f"Generated {len(trades)} signals.")
    
    # 5. Simulation
    print("Running Tick Simulation...")
    cands = []
    for i, row in trades.iterrows():
        cands.append({
            'time': row['timestamp'],
            'pair': row['pair'].lower(),
            'type': row['side'],
            'price': row['close'],
            'tp': 10.0, # Execution TP is 10
            'sl': 40.0,
            'yyyymm': row['timestamp'].strftime('%Y%m')
        })
        
    results = precompute_trade_outcomes(cands)
    
    # 6. Analysis
    print("\n--- Monthly Performance (Targets 10/10) ---")
    print(f"{'Month':<10} | {'Trades':<8} | {'Buy Trades':<10} | {'Sell Trades':<11} | {'Total PnL':<10} | {'Bias':<10}")
    print("-" * 80)
    
    monthly_stats = {}
    
    for r in results:
        if 'gross_pnl_bps' not in r: continue
        
        m = r['time'].strftime('%Y-%m')
        pnl = r['gross_pnl_bps'] - 0.5 - r.get('exit_spread_bps', 0.0)
        
        if m not in monthly_stats:
            monthly_stats[m] = {'b_cnt':0, 's_cnt':0, 'pnl':0}
            
        monthly_stats[m]['pnl'] += pnl
        if r['type'] == 'BUY': monthly_stats[m]['b_cnt'] += 1
        else: monthly_stats[m]['s_cnt'] += 1
        
    months = sorted(monthly_stats.keys())
    
    total_year = 0
    for m in months:
        s = monthly_stats[m]
        count = s['b_cnt'] + s['s_cnt']
        
        # Bias check
        if s['b_cnt'] > 0 and s['s_cnt'] > 0: bias = "Balanced"
        elif s['b_cnt'] > 0: bias = "Long Only"
        elif s['s_cnt'] > 0: bias = "Short Only"
        else: bias = "-"
        
        print(f"{m:<10} | {count:<8} | {s['b_cnt']:<10} | {s['s_cnt']:<11} | {s['pnl']:<10.0f} | {bias:<10}")
        total_year += s['pnl']
        
    print("-" * 80)
    print(f"Total Year PnL: {total_year:.0f} BPS")
    
    # Comparison Logic
    print("\n--- Comparison ---")
    print(f"Aligned (10/10): {total_year:.0f} BPS")
    print(f"Ref (15/15):     +23193 BPS")
    
    diff = total_year - 23193
    print(f"Difference: {diff:+.0f} BPS")

if __name__ == "__main__":
    train_target_10_experiment()
