
import sys
import os
import glob
import pandas as pd
import polars as pl
import numpy as np
import lightgbm as lgb
from datetime import datetime, timezone, timedelta
from dateutil.relativedelta import relativedelta

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../analysis')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../ftmo')))

import titan_config as cfg
import ftmo_config as ftmo_cfg
# Import NewsFilter
from news_filter import NewsFilter

def run_monthly_retraining():
    print("=== Simulating Monthly Retraining (Drift Mitigation) ===")
    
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
    
    # Calc Targets (Same logic as gen_signals)
    full_df = full_df.with_columns([
        pl.col('high').rolling_max(16).shift(-16).over('pair').alias('fwd_high'),
        pl.col('low').rolling_min(16).shift(-16).over('pair').alias('fwd_low')
    ]).with_columns([
        ((pl.col('fwd_high') - pl.col('close')) / pl.col('close') * 10000).alias('target_gain'),
        ((pl.col('fwd_low') - pl.col('close')) / pl.col('close') * 10000).alias('target_drop')
    ]).filter(pl.col('target_gain').is_not_null())
    
    # 2. Iterate Months of 2025
    months = [datetime(2025, i, 1, tzinfo=timezone.utc) for i in range(1, 13)]
    
    combined_signals = []
    
    nf = NewsFilter() # Load once
    
    for start_month in months:
        end_month = start_month + relativedelta(months=1)
        print(f"\nProcessing {start_month.strftime('%Y-%m')}...")
        
        # Train Window: All data < Start of this month
        # Test Window: This month
        
        train_pl = full_df.filter(pl.col('timestamp') < start_month)
        test_pl = full_df.filter((pl.col('timestamp') >= start_month) & (pl.col('timestamp') < end_month))
        
        if len(test_pl) == 0:
            print("  No test data.")
            continue
            
        # Sampling for Training Speed?
        # Use last 12 months only? Or full history?
        # Full history is better for robustness, but slower.
        # Let's use full history for now (approx 2M rows).
        
        pdf_train = train_pl.to_pandas()
        pdf_test = test_pl.to_pandas()
        
        # Check features exist
        valid_features = [f for f in feature_cols if f in pdf_train.columns]
        if not valid_features:
            print("  No valid features found!")
            continue

        X_train = pdf_train[valid_features].fillna(0)
        y_buy = (pdf_train['target_gain'] >= cfg.BUY_TARGET_BPS).astype(int)
        y_sell = (pdf_train['target_drop'] <= cfg.SELL_TARGET_BPS).astype(int)
        
        # Train
        # We use slightly faster params for iteration speed if needed?
        # cfg.LGB_PARAMS are standard.
        model_buy = lgb.LGBMClassifier(**cfg.LGB_PARAMS, verbose=-1)
        model_sell = lgb.LGBMClassifier(**cfg.LGB_PARAMS, verbose=-1)
        
        model_buy.fit(X_train, y_buy)
        model_sell.fit(X_train, y_sell)
        
        # Predict
        X_test = pdf_test[valid_features].fillna(0)
        pdf_test['prob_buy'] = model_buy.predict_proba(X_test)[:, 1]
        pdf_test['prob_sell'] = model_sell.predict_proba(X_test)[:, 1]
        
        # Filter Signals
        buy_sig = pdf_test[pdf_test['prob_buy'] >= cfg.BUY_PROB_THRESHOLD].copy()
        buy_sig['side'] = 'BUY'; buy_sig['prob'] = buy_sig['prob_buy']
        buy_sig['tp'] = cfg.BUY_TP_BPS; buy_sig['sl'] = cfg.BUY_SL_BPS
        
        sell_sig = pdf_test[pdf_test['prob_sell'] >= cfg.SELL_PROB_THRESHOLD].copy()
        sell_sig['side'] = 'SELL'; sell_sig['prob'] = sell_sig['prob_sell']
        sell_sig['tp'] = cfg.SELL_TP_BPS; sell_sig['sl'] = cfg.SELL_SL_BPS
        
        sigs = pd.concat([buy_sig, sell_sig])
        
        # Duplicate Removal
        sigs = sigs.sort_values('prob', ascending=False).drop_duplicates(['pair', 'timestamp'])
        
        # News Filter
        if len(sigs) > 0:
             pl_sigs = pl.from_pandas(sigs)
             pl_sigs = nf.apply_filter(pl_sigs) # Adds news_restricted
             sigs = pl_sigs.filter(pl.col('news_restricted') == False).to_pandas()
             
        combined_signals.append(sigs)
        print(f"  Generated {len(sigs)} signals.")
        
    # 3. Save Combined
    if combined_signals:
        final_df = pd.concat(combined_signals).sort_values('timestamp')
        
        # Save to special path
        out_path = 'src/ftmo/signals_2025_retrained.parquet'
        final_df.to_parquet(out_path)
        print(f"\nSaved Retrained Signals to {out_path} ({len(final_df)} total).")
        
        # 4. Compare with Baseline
        # We can implement simple drift check here?
        # Or just tell user to run analyze_drift on this new file.
        
    else:
        print("No signals generated.")

if __name__ == "__main__":
    run_monthly_retraining()
