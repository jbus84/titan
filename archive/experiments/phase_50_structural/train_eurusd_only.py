
import os
import sys
import polars as pl
import pandas as pd
import lightgbm as lgb
import joblib
from datetime import datetime, timezone
import json

# Add project root to sys.path
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
except ImportError:
    print("Run from root")
    sys.exit(1)

def train_eurusd_model():
    print("=== EURUSD SINGLE PAIR TRAINING ===")
    print(">>> STRATEGY: Train on 100% of EURUSD Data (2018-2023) <<<")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # 1. FILTER FOR EURUSD ONLY
    original_rows = len(df)
    df = df.filter(pl.col('pair') == 'EURUSD')
    print(f"Pair Filter Applied: Keep EURUSD only. Rows: {len(df):,} (from {original_rows:,})")
    
    # 2. ADD STATIONARY FEATURES (On The Fly - Parity with Global Model)
    # 1920 bars = 20 days.
    print("Engineering Stationary Features (Rolling 20-Day)...")
    
    # Check if columns exist (if dataset was updated), else calculate key dependencies
    # avg_dur_5bps and vol_1h should exist in the loaded data.
    
    df = df.with_columns([
        (pl.col("avg_dur_5bps").rolling_mean(window_size=1920)).alias("_avg_dur_baseline"),
        (pl.col("vol_1h").rolling_mean(window_size=1920)).alias("_vol_1h_baseline")
    ])
    df = df.with_columns([
        (pl.col("avg_dur_5bps") / (pl.col("_avg_dur_baseline") + 0.01)).alias("avg_dur_5bps_rel"),
        (pl.col("vol_1h") / (pl.col("_vol_1h_baseline") + 0.01)).alias("vol_1h_rel")
    ])
    
    # 3. STRICT OOS CUTOFF (2018-2023)
    cutoff = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    original_rows_eur = len(df)
    df = df.filter(pl.col('timestamp') < cutoff)
    print(f"OOS Filter Applied: Dropped {original_rows_eur - len(df):,} rows. Training Set: {len(df):,}")
    
    pdf = df.to_pandas()
    
    # 4. Configuration (Single Pair Model)
    models_config = [
        {"name": "eurusd_20_buy",  "target": "buy_label_20"},
        {"name": "eurusd_20_sell", "target": "sell_label_20"}
    ]
    
    # Robust Params (Conservative)
    params = {
        'objective': 'multiclass',
        'num_class': 3,
        'verbosity': -1,
        'boosting_type': 'gbdt',
        'n_jobs': -1,
        'seed': 42,
        'learning_rate': 0.05,
        'num_leaves': 31, # Smaller leaves for single pair to prevent memorization
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5
    }
    
    features = [c for c in trainer.feature_cols if c in pdf.columns]
    
    output_dir = "models/eurusd_pivot"
    os.makedirs(output_dir, exist_ok=True)
    
    metadata = {}
    
    for cfg in models_config:
        print(f"\nTraining Model: {cfg['name']} (Target: {cfg['target']})...")
        
        # NO REGIME FILTERING -> Use all PDF
        train_df = pdf
        
        # Prepare XY
        target_col = cfg['target']
        if target_col not in train_df:
            print(f"  Target {target_col} not found!")
            continue
            
        y = train_df[target_col].astype(int)
        valid_idx = train_df[target_col].notnull()
        X = train_df.loc[valid_idx, features]
        y = y[valid_idx]
        
        print(f"  Training Samples: {len(X):,}")
        
        # Train
        clf = lgb.LGBMClassifier(**params)
        clf.fit(X, y)
        
        # Save
        model_path = f"{output_dir}/{cfg['name']}.joblib"
        joblib.dump(clf, model_path)
        print(f"  Saved to {model_path}")
        
        metadata[cfg['name']] = {
            "regime": "EURUSD_ONLY",
            "target": target_col,
            "features": features,
            "path": model_path
        }
        
    with open(f"{output_dir}/eurusd_metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)
        
    print(f"\nEURUSD Training Complete. Models in {output_dir}")

if __name__ == "__main__":
    train_eurusd_model()
