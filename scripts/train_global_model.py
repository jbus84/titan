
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

def train_global_model():
    print("=== GLOBAL MODEL TRAINING (TITAN GLOBAL) ===")
    print(">>> STRATEGY: Train on 100% of Data (All Regimes) <<<")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # 1. ADD STATIONARY FEATURES (On The Fly)
    # We must do this BEFORE OOS filtering to ensure the rolling window has data
    # But wait, df is already loaded.
    # 1920 bars = 20 days.
    print("Engineering Stationary Features (Rolling 20-Day)...")
    
    # Check if columns exist (if dataset was updated), else calculate key dependencies
    # avg_dur_5bps and vol_1h should exist in the loaded data.
    
    # We need to ensure we use Polars for speed
    df = df.with_columns([
        (pl.col("avg_dur_5bps").rolling_mean(window_size=1920)).alias("_avg_dur_baseline"),
        (pl.col("vol_1h").rolling_mean(window_size=1920)).alias("_vol_1h_baseline")
    ])
    df = df.with_columns([
        (pl.col("avg_dur_5bps") / (pl.col("_avg_dur_baseline") + 0.01)).alias("avg_dur_5bps_rel"),
        (pl.col("vol_1h") / (pl.col("_vol_1h_baseline") + 0.01)).alias("vol_1h_rel")
    ])
    
    # 2. STRICT OOS CUTOFF (2018-2023)
    cutoff = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    original_rows = len(df)
    df = df.filter(pl.col('timestamp') < cutoff)
    print(f"OOS Filter Applied: Dropped {original_rows - len(df):,} rows. Training Set: {len(df):,}")
    
    pdf = df.to_pandas()
    
    # 3. Configuration (Single Global Model pair)
    models_config = [
        {"name": "global_stat_20_buy",  "target": "buy_label_20"}, # New Name: global_stat
        {"name": "global_stat_20_sell", "target": "sell_label_20"}
    ]
    
    # Robust Params (Slightly more conservative to prevent overfitting given the noise)
    params = {
        'objective': 'multiclass',
        'num_class': 3,
        'verbosity': -1,
        'boosting_type': 'gbdt',
        'n_jobs': -1,
        'seed': 42,
        'learning_rate': 0.05,
        'num_leaves': 63, # Increased slightly as data is bigger and more complex
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5
    }
    
    features = [c for c in trainer.feature_cols if c in pdf.columns]
    
    output_dir = "models/global_pivot"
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
        
        print(f"  Training Samples: {len(X):,} (Full Market History)")
        
        # Train
        clf = lgb.LGBMClassifier(**params)
        clf.fit(X, y)
        
        # Save
        model_path = f"{output_dir}/{cfg['name']}.joblib"
        joblib.dump(clf, model_path)
        print(f"  Saved to {model_path}")
        
        metadata[cfg['name']] = {
            "regime": "GLOBAL",
            "target": target_col,
            "features": features,
            "path": model_path
        }
        
    with open(f"{output_dir}/global_metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)
        
    print(f"\nGlobal Training Complete. Models in {output_dir}")

if __name__ == "__main__":
    train_global_model()
