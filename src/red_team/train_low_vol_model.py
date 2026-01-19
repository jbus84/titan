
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

def train_low_vol_experiment():
    print("=== Low Volatility Model Experiment ===")
    
    # Configuration
    VOL_THRESHOLD = 8.0 # BPS per hour (approx 8 pips)
    SPECIALIST_TP = 5.0
    SPECIALIST_SL = 20.0 # 4:1 ratio like standard (10/40)
    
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
    
    # Check 'vol_1h' existence
    if 'vol_1h' not in full_df.columns:
        print("Error: vol_1h missing.")
        return

    # Split Train/Test
    test_start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    
    df_train = full_df.filter(pl.col('timestamp') < test_start)
    df_test_gen = full_df.filter(pl.col('timestamp') >= test_start) # For generation
    
    # Filter Test set to ONLY Low Volatility (The Regime we care about)
    df_test_low_vol = df_test_gen.filter(pl.col('vol_1h') < VOL_THRESHOLD)
    
    print(f"Total Test Data (2025): {len(df_test_gen)}")
    print(f"Low Vol Test Data (<{VOL_THRESHOLD}): {len(df_test_low_vol)} ({len(df_test_low_vol)/len(df_test_gen)*100:.1f}%)")
    
    # --- MODEL A: BASELINE (Target 10, Train on All) ---
    print("\n--- Training Baseline Model (Target 10, All Data) ---")
    pdf_train = df_train.to_pandas()
    valid_feats = [f for f in feature_cols if f in pdf_train.columns]
    
    X_train = pdf_train[valid_feats].fillna(0)
    y_buy = (pdf_train['target_gain'] >= 10.0).astype(int)
    y_sell = (pdf_train['target_drop'] <= -10.0).astype(int) # Sell target is negative return? NO, Titan logic uses dist.
    # Titan gen_ftmo_signals: y_sell = target_drop <= -10. Wait.
    # config: SELL_TARGET_BPS = -10.
    # target_drop is (low - close)/close. So yes, <= -10.
    
    m_base_buy = lgb.LGBMClassifier(**cfg.LGB_PARAMS, verbose=-1).fit(X_train, y_buy)
    m_base_sell = lgb.LGBMClassifier(**cfg.LGB_PARAMS, verbose=-1).fit(X_train, y_sell)
    
    # Predict on Low Vol Test
    pdf_test_lv = df_test_low_vol.to_pandas()
    X_test_lv = pdf_test_lv[valid_feats].fillna(0)
    
    probs_base_b = m_base_buy.predict_proba(X_test_lv)[:, 1]
    probs_base_s = m_base_sell.predict_proba(X_test_lv)[:, 1]
    
    # Sim Baseline PnL
    # TP 10, SL 40
    # Simple simulation: assume outcomes roughly match target hit?
    # No, we must check actual outcome.
    
    def simulate_pnl(df, probs_b, probs_s, tp, sl, thresh=0.65):
        df['prob_b'] = probs_b
        df['prob_s'] = probs_s
        
        # Select Trades
        trades_b = df[df['prob_b'] > thresh].copy()
        trades_b['side'] = 'BUY'
        trades_s = df[df['prob_s'] > thresh].copy()
        trades_s['side'] = 'SELL'
        
        trades = pd.concat([trades_b, trades_s])
        print(f"  Trades Taken: {len(trades)}")
        
        if len(trades) == 0: return 0
        
        # Outcome Logic (Simplified)
        # We have fwd_high (16 bar), fwd_low.
        # This is strictly max excursion in 4 hours.
        # It's an approximation.
        # WIN: fwd_high >= TP (Buy).
        # LOSS: fwd_low <= -SL (Buy).
        # IF BOTH: Which happened first? We don't know from this data.
        # Assuming TP is smaller (10 vs 40), TP likely hit first?
        # Let's be conservative: If Low <= -SL, Loss. Else if High >= TP, Win.
        
        outcomes = []
        for i, row in trades.iterrows():
            if row['side'] == 'BUY':
                gain = row['target_gain'] # Max gain 16 bars
                drop = row['target_drop'] # Max drop 16 bars (negative)
                
                # Check SL first (Conservative)
                if drop <= -sl:
                    pnl = -sl
                elif gain >= tp:
                    pnl = tp
                else:
                    pnl = row['close'] # No? We close at end of 16 bars?
                    # Titan logic uses `reconstruct_equity` which scans ticks.
                    # Here we approximate with "Close at 16 bars" if no limit hit.
                    # We don't have Close[t+16].
                    # Let's assume Break Even or slight loss (Spread).
                    pnl = -2.0 # Spread cost
            else:
                gain = row['target_drop'] # Down move (negative)
                drop = row['target_gain'] # Adverse (positive)
                
                # Sell: Profit if gain <= -tp. Loss if drop >= sl.
                if drop >= sl:
                    pnl = -sl
                elif gain <= -tp:
                    pnl = tp
                else:
                    pnl = -2.0
                    
            outcomes.append(pnl - 0.5) # Commission
            
        return np.sum(outcomes)

    pnl_base = simulate_pnl(pdf_test_lv.copy(), probs_base_b, probs_base_s, 10.0, 40.0)
    print(f"  Baseline PnL (Low Vol): {pnl_base:.1f} BPS")
    
    # --- MODEL B: SPECIALIST (Target 5, Low Vol Data) ---
    print("\n--- Training Specialist Model (Target 5, Low Vol Data Only) ---")
    
    # Filter Train
    df_train_lv = df_train.filter(pl.col('vol_1h') < VOL_THRESHOLD)
    pdf_train_lv = df_train_lv.to_pandas()
    print(f"  Training Data: {len(pdf_train_lv)} rows (Filtered < {VOL_THRESHOLD})")
    
    X_train_lv = pdf_train_lv[valid_feats].fillna(0)
    y_buy_lv = (pdf_train_lv['target_gain'] >= SPECIALIST_TP).astype(int)
    y_sell_lv = (pdf_train_lv['target_drop'] <= -SPECIALIST_TP).astype(int)
    
    m_spec_buy = lgb.LGBMClassifier(**cfg.LGB_PARAMS, verbose=-1).fit(X_train_lv, y_buy_lv)
    m_spec_sell = lgb.LGBMClassifier(**cfg.LGB_PARAMS, verbose=-1).fit(X_train_lv, y_sell_lv)
    
    probs_spec_b = m_spec_buy.predict_proba(X_test_lv)[:, 1]
    probs_spec_s = m_spec_sell.predict_proba(X_test_lv)[:, 1]
    
    pnl_spec = simulate_pnl(pdf_test_lv.copy(), probs_spec_b, probs_spec_s, SPECIALIST_TP, SPECIALIST_SL)
    print(f"  Specialist PnL (Low Vol): {pnl_spec:.1f} BPS")
    
    # Comparison
    print("\n=== Result ===")
    if pnl_spec > pnl_base:
        print(f"SUCCESS: Specialist Model outperforms Baseline by {pnl_spec - pnl_base:.1f} BPS.")
        print("Recommendation: Implement Dual Model strategy.")
    else:
        print(f"FAIL: Baseline Model outperforms/equals Specialist ({pnl_base:.1f} vs {pnl_spec:.1f}).")
        print("Recommendation: Do not use Specialist model. Low Vol is simply hard to trade.")

if __name__ == "__main__":
    train_low_vol_experiment()
