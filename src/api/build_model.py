import sys
import os
import glob
import pandas as pd
import polars as pl
import lightgbm as lgb
import joblib
from datetime import datetime, timezone

# Add paths
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../analysis')))

from src.core import titan_config as cfg
import ftmo.ftmo_config as ftmo_cfg

def build_production_models():
    print("=== Building Titan Production Models ===")
    
    feature_cols = [
        'vol_1h', 'vol_4h', 'vol_24h', 
        'roc_1h', 'roc_4h', 
        'rsi_14', 'dist_sma50', 'dist_sma200',
        'rv_15m', 'range_1h', 'atr_14'
    ]
    
    # Data Paths
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../data'))
    features_dir = os.path.join(data_dir, 'ml/features_ohlc')
    models_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../models'))
    
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
        
    print(f"Loading features from {features_dir}...")
    
    # 1. Load Data
    all_dfs = []
    feature_files = glob.glob(os.path.join(features_dir, '*.parquet'))
    
    for f in feature_files:
        pair_name = os.path.basename(f).replace('_ohlc.parquet', '')
        if pair_name not in ftmo_cfg.SYMBOLS:
            continue
        try:
            df = pl.read_parquet(f)
            df = df.with_columns(pl.lit(pair_name).alias('pair'))
            all_dfs.append(df)
        except Exception as e:
            print(f"Skipping {pair_name}: {e}")
            
    if not all_dfs:
        print("No data found!")
        return

    full_df = pl.concat(all_dfs, how='diagonal')
    full_df = full_df.sort(['pair', 'timestamp'])
    
    # 2. Compute Targets (Same logic as gen_ftmo_signals.py)
    print("Computing Targets...")
    full_df = full_df.with_columns([
        pl.col('high').rolling_max(window_size=16).shift(-16).over('pair').alias('fwd_high_16'),
        pl.col('low').rolling_min(window_size=16).shift(-16).over('pair').alias('fwd_low_16')
    ])
    
    full_df = full_df.with_columns([
        ((pl.col('fwd_high_16') - pl.col('close')) / pl.col('close') * 10000).alias('target_max_gain'),
        ((pl.col('fwd_low_16') - pl.col('close')) / pl.col('close') * 10000).alias('target_max_drop')
    ])
    
    full_df = full_df.drop(['fwd_high_16', 'fwd_low_16'])
    full_df = full_df.filter(pl.col('target_max_gain').is_not_null() & pl.col('target_max_drop').is_not_null())
    
    # 3. Filter Training Data
    # For Production, we might want to train on EVERYTHING up to "Now".
    # Or keep the "Pre-2025" logic to match the Verification?
    # To be "Production Ready" implies we want the *verified* model.
    # The verified model was trained on < 2025.
    # If we include 2025, we are changing the model.
    # Let's stick to < 2025 for V2.0.0 reproduction.
    # Future versions (Phase 2) will include retraining.
    
    test_start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    train_df = full_df.filter(pl.col('timestamp') < test_start)
    
    print(f"Training on {len(train_df)} rows (< 2025).")
    
    pdf_train = train_df.to_pandas()
    
    # Dynamic Feature Selection (Handle missing columns)
    valid_features = [f for f in feature_cols if f in pdf_train.columns]
    if len(valid_features) < len(feature_cols):
        print(f"Warning: Missing features. Used: {valid_features}")
        
    X_train = pdf_train[valid_features]
    
    y_buy = (pdf_train['target_max_gain'] >= cfg.BUY_TARGET_BPS).astype(int)
    y_sell = (pdf_train['target_max_drop'] <= cfg.SELL_TARGET_BPS).astype(int)
    
    # 4. Train
    print("Training Buy Model...")
    buy_model = lgb.LGBMClassifier(**cfg.LGB_PARAMS)
    buy_model.fit(X_train, y_buy)
    
    print("Training Sell Model...")
    sell_model = lgb.LGBMClassifier(**cfg.LGB_PARAMS)
    sell_model.fit(X_train, y_sell)
    
    # 5. Save
    buy_path = os.path.join(models_dir, 'prod_buy.joblib')
    sell_path = os.path.join(models_dir, 'prod_sell.joblib')
    
    joblib.dump(buy_model, buy_path)
    joblib.dump(sell_model, sell_path)
    
    print(f"Models saved to:\n  {buy_path}\n  {sell_path}")

if __name__ == "__main__":
    build_production_models()
