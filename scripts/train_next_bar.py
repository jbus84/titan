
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

def train_next_bar_models():
    print("=== NEXT-BAR (H=1) SPECIALIST TRAINING ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # 1. CALCULATE TARGETS
    print("Calculating H=1 Targets...")
    if 'close' in df.columns:
        df = df.with_columns([
            # 1 = UP, 0 = DOWN (Next close > Current close)
            (pl.col('close').shift(-1) > pl.col('close')).cast(pl.Int32).alias('target_h1')
        ])
    else:
        print("Error: 'close' column missing.")
        return

    # 2. DEFINE REGIMES
    df = df.with_columns([
        ((pl.col("avg_dur_5bps") < 3.3) & (pl.col("avg_dur_3bps") < 2.5)).alias("is_HighVelocity"),
    ])

    # 3. CONFIG: High Velocity Candidates Only
    candidates = [
        {"pair": "EURUSD", "regime": "is_HighVelocity", "name": "eurusd_highvel_h1"},
        {"pair": "GBPUSD", "regime": "is_HighVelocity", "name": "gbpusd_highvel_h1"},
        {"pair": "USDCAD", "regime": "is_HighVelocity", "name": "usdcad_highvel_h1"},
    ]
    
    # 4. STRICT OOS CUTOFF (2018-2023)
    cutoff = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    original_rows = len(df)
    
    # Drop last row (null target)
    df = df.drop_nulls(subset=['target_h1'])
    
    df = df.filter(pl.col('timestamp') < cutoff)
    print(f"OOS Filter Applied. Training Set: {len(df):,}")
    
    pdf = df.to_pandas()
    
    # Params (Binary Classification)
    params = {
        'objective': 'binary',
        'metric': 'auc',
        'verbosity': -1,
        'boosting_type': 'gbdt',
        'n_jobs': -1,
        'seed': 42,
        'learning_rate': 0.05,
        'num_leaves': 31,
        'feature_fraction': 0.7,
        'bagging_fraction': 0.7,
        'bagging_freq': 5
    }
    
    features = [c for c in trainer.feature_cols if c in pdf.columns]
    
    output_dir = "models/h1"
    os.makedirs(output_dir, exist_ok=True)
    
    for cfg in candidates:
        print(f"\nTraining H=1 Specialist: {cfg['name']}...")
        print(f"  - Pair:   {cfg['pair']}")
        
        # FILTER
        train_df = pdf[
            (pdf['pair'] == cfg['pair']) & 
            (pdf[cfg['regime']] == True)
        ]
        
        if len(train_df) < 500:
            print(f"  WARNING: Not enough training data ({len(train_df)} rows). Skipping.")
            continue
            
        y = train_df['target_h1']
        X = train_df[features]
        
        print(f"  Samples: {len(X):,}")
        print(f"  Base Rate (UP): {y.mean():.2%}")
        
        # Train
        clf = lgb.LGBMClassifier(**params)
        clf.fit(X, y)
        
        # Save
        model_path = f"{output_dir}/{cfg['name']}.joblib"
        joblib.dump(clf, model_path)
        print(f"  Saved to {model_path}")
        
    print(f"\nH=1 Training Complete. Models in {output_dir}")

if __name__ == "__main__":
    train_next_bar_models()
