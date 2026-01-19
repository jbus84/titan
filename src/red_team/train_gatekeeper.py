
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

# Override TICK_ROOT to local data directory
cfg.TICK_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../data'))
print(f"Set TICK_ROOT to: {cfg.TICK_ROOT}")

def train_gatekeeper_experiment():
    print("=== Gatekeeper Model Experiment (Target 5 Confirmation) ===")
    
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
    
    # Split Train/Test
    test_start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    # H2 2025 Analysis Focus
    h2_start = datetime(2025, 7, 1, tzinfo=timezone.utc)
    
    train_pl = full_df.filter(pl.col('timestamp') < test_start)
    test_pl = full_df.filter(pl.col('timestamp') >= test_start)
    
    # Train
    print("\n--- Training Models ---")
    pdf_train = train_pl.to_pandas()
    # Check features
    use_cols = [c for c in feature_cols if c in pdf_train.columns]
    X_train = pdf_train[use_cols].fillna(0)
    
    # Model A: Baseline (Production Targets)
    print(f"Training Baseline (Targets: Buy={cfg.BUY_TARGET_BPS}, Sell={cfg.SELL_TARGET_BPS})...")
    y_buy_base = (pdf_train['target_gain'] >= cfg.BUY_TARGET_BPS).astype(int)
    y_sell_base = (pdf_train['target_drop'] <= cfg.SELL_TARGET_BPS).astype(int)
    
    m_base_buy = lgb.LGBMClassifier(**cfg.LGB_PARAMS, verbose=-1).fit(X_train, y_buy_base)
    m_base_sell = lgb.LGBMClassifier(**cfg.LGB_PARAMS, verbose=-1).fit(X_train, y_sell_base)
    
    # Model B: Gatekeeper (Target 5)
    print("Training Gatekeeper (Target 5)...")
    y_buy_5 = (pdf_train['target_gain'] >= 5.0).astype(int)
    y_sell_5 = (pdf_train['target_drop'] <= -5.0).astype(int)
    
    m_gate_buy = lgb.LGBMClassifier(**cfg.LGB_PARAMS, verbose=-1).fit(X_train, y_buy_5)
    m_gate_sell = lgb.LGBMClassifier(**cfg.LGB_PARAMS, verbose=-1).fit(X_train, y_sell_5)
    
    # Predict
    print("\nGenerating Predictions...")
    pdf_test = test_pl.to_pandas()
    X_test = pdf_test[use_cols].fillna(0)
    
    # Baseline Probs
    pdf_test['prob_10_buy'] = m_base_buy.predict_proba(X_test)[:, 1]
    pdf_test['prob_10_sell'] = m_base_sell.predict_proba(X_test)[:, 1]
    
    # Gatekeeper Probs
    pdf_test['prob_5_buy'] = m_gate_buy.predict_proba(X_test)[:, 1]
    pdf_test['prob_5_sell'] = m_gate_sell.predict_proba(X_test)[:, 1]
    
    # Filter for Full Year 2025
    df_eval = pdf_test.copy()
    print(f"Full Year 2025 Rows: {len(df_eval)}")
    
    # --- Robust Simulation with ftmo_sim ---
    from ftmo_sim import precompute_trade_outcomes

    print("\nRunning Robust Tick Simulation (this may take a moment)...")

    # Helper to run sim
    def run_robust_sim(df_selected, label):
        candidates = []
        for i, row in df_selected.iterrows():
            candidates.append({
                'time': row['timestamp'],
                'pair': row['pair'],
                'type': 'BUY' if row['prob_10_buy'] > 0 else 'SELL', # Logic handled below
                'price': row['close'],
                'tp': 10.0,
                'sl': 40.0,
                'yyyymm': row['timestamp'].strftime('%Y-%m'),
                # For debugging/tracking
                'p10_b': row['prob_10_buy'],
                'p10_s': row['prob_10_sell']
            })
            
        # Dedupe or prioritization handled? Sim does straight execution.
        # We need to Construct the Trade List correctly.
        # Logic: If Prob_B > thresh, Buy. If Prob_S > thresh, Sell.
        # We need to construct specific lists for Buy and Sell.
        pass

    # Better approach: process the df to build final candidate list first
    
    def get_candidates(df, thresh_base, thresh_gate):
        trades_b = df[(df['prob_10_buy'] >= thresh_base)].copy()
        if thresh_gate > 0:
            trades_b = trades_b[trades_b['prob_5_buy'] >= thresh_gate]
        trades_b['side'] = 'BUY'
        
        trades_s = df[(df['prob_10_sell'] >= thresh_base)].copy()
        if thresh_gate > 0:
            trades_s = trades_s[trades_s['prob_5_sell'] >= thresh_gate]
        trades_s['side'] = 'SELL'
        
        trades = pd.concat([trades_b, trades_s]).sort_values('timestamp')
        
        cands = []
        for i, row in trades.iterrows():
            cands.append({
                'time': row['timestamp'],
                'pair': row['pair'].lower(), # Lowercase for directory matching
                'type': row['side'],
                'price': row['close'],
                'tp': 10.0,
                'sl': 40.0,
                'yyyymm': row['timestamp'].strftime('%Y%m')
            })
        return cands

    # 1. Baseline Candidates (0.65, 0.0)
    cands_base = get_candidates(df_eval, 0.65, 0.0)
    print(f"Baseline Candidates: {len(cands_base)}")
    results_base = precompute_trade_outcomes(cands_base)
    
    # 2. Gatekeeper Candidates (0.65, 0.90)
    cands_gate = get_candidates(df_eval, 0.65, 0.90)
    print(f"Gatekeeper Candidates: {len(cands_gate)}")
    results_gate = precompute_trade_outcomes(cands_gate)
    
    # 3. Monthly Aggregation
    months = sorted(df_eval['timestamp'].dt.strftime('%Y-%m').unique())
    
    print("\n--- Monthly Breakdown (Robust Simulation) ---")
    print(f"{'Month':<10} | {'Base Trades':<11} | {'Base PnL':<10} | {'Gate Trades':<11} | {'Gate PnL':<10} | {'Reduction':<10}")
    print("-" * 80)
    
    def calc_monthly(results, m):
        subset = [r for r in results if r['yyyymm'] == m and 'gross_pnl_bps' in r]
        count = len(subset)
        pnl = sum([r['gross_pnl_bps'] - 0.5 - r.get('exit_spread_bps', 0.0) for r in subset])
        return count, pnl

    for m in months:
        nb, pb = calc_monthly(results_base, m)
        ng, pg = calc_monthly(results_gate, m)
        
        red = (1 - ng/nb)*100 if nb > 0 else 0
        
        print(f"{m:<10} | {nb:<11} | {pb:<10.0f} | {ng:<11} | {pg:<10.0f} | {red:>8.1f}%")

if __name__ == "__main__":
    train_gatekeeper_experiment()
