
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

def train_regime_router():
    print("=== REGIME-ROUTER SPECIALIST TRAINING ===")
    print(">>> STRATEGY: Train Specialist Models on Survivor Segments (2018-2023) <<<")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # 1. DEFINE REGIMES (Hard-coded from Specification)
    print("Applying Regime Logic...")
    df = df.with_columns([
        ((pl.col("avg_dur_5bps") < 3.3) & (pl.col("avg_dur_3bps") < 2.5)).alias("is_HighVelocity"),
        ((pl.col("avg_dur_5bps").is_between(3.3, 4.3)) & (pl.col("avg_dur_3bps").is_between(2.0, 2.5))).alias("is_MeanReversion"),
        ((pl.col("avg_dur_5bps") > 7.0) | (pl.col("avg_dur_3bps") > 4.0)).alias("is_StickyChop"),
        ((pl.col("avg_dur_5bps").is_between(5.5, 7.0)) & (pl.col("avg_dur_3bps").is_between(3.0, 3.9))).alias("is_SlowDiffusion"),
    ])

    # 2. CONFIG: Survivors & Expansion (Tier 1 & 2)
    specialists = [
        # Tier 1 (Survivors)
        {"pair": "EURGBP", "regime": "is_MeanReversion", "target": 20, "name": "eurgbp_meanrev_20"},
        {"pair": "GBPUSD", "regime": "is_HighVelocity",  "target": 20, "name": "gbpusd_highvel_20"},
        {"pair": "EURUSD", "regime": "is_HighVelocity",  "target": 20, "name": "eurusd_highvel_20"},
        
        # Tier 2 (Expansion)
        {"pair": "USDJPY", "regime": "is_SlowDiffusion", "target": 20, "name": "usdjpy_slowdiff_20"},
        {"pair": "USDCAD", "regime": "is_HighVelocity",  "target": 20, "name": "usdcad_highvel_20"},
        {"pair": "EURUSD", "regime": "is_MeanReversion", "target": 20, "name": "eurusd_meanrev_20"},
    ]
    
    # 3. STRICT OOS CUTOFF (2018-2023)
    cutoff = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    original_rows = len(df)
    df = df.filter(pl.col('timestamp') < cutoff)
    print(f"OOS Filter Applied: Dropped {original_rows - len(df):,} rows. Training Set: {len(df):,}")
    
    pdf = df.to_pandas()
    
    # Robust Params (Conservative for Specialists - Lower Complexity)
    params = {
        'objective': 'multiclass',
        'num_class': 3,
        'verbosity': -1,
        'boosting_type': 'gbdt',
        'n_jobs': -1,
        'seed': 42,
        'learning_rate': 0.05,
        'num_leaves': 20, # Reduced from 31 to prevent overfitting on smaller samples
        'feature_fraction': 0.7,
        'bagging_fraction': 0.7,
        'bagging_freq': 5
    }
    
    features = [c for c in trainer.feature_cols if c in pdf.columns]
    
    output_dir = "models/router"
    os.makedirs(output_dir, exist_ok=True)
    
    metadata = {}
    
    for cfg in specialists:
        print(f"\nTraining Specialist: {cfg['name']}...")
        print(f"  - Pair:   {cfg['pair']}")
        print(f"  - Regime: {cfg['regime']}")
        
        # FILTER
        train_df = pdf[
            (pdf['pair'] == cfg['pair']) & 
            (pdf[cfg['regime']] == True)
        ]
        
        if len(train_df) < 500:
            print(f"  WARNING: Not enough training data ({len(train_df)} rows). Skipping.")
            continue
            
        target_col_buy = f"buy_label_{cfg['target']}"
        target_col_sell = f"sell_label_{cfg['target']}"
        
        for side, target_col in [('buy', target_col_buy), ('sell', target_col_sell)]:
            model_name = f"{cfg['name']}_{side}"
            
            if target_col not in train_df:
                print(f"  Target {target_col} not found!")
                continue
                
            y = train_df[target_col].astype(int)
            # Valid idx
            valid_idx = train_df[target_col].notnull()
            X = train_df.loc[valid_idx, features]
            y = y[valid_idx]
            
            print(f"  Side {side.upper()}: {len(X):,} samples")
            
            # Train
            clf = lgb.LGBMClassifier(**params)
            clf.fit(X, y)
            
            # Save
            model_path = f"{output_dir}/{model_name}.joblib"
            joblib.dump(clf, model_path)
            print(f"  Saved to {model_path}")
            
            metadata[model_name] = {
                "pair": cfg['pair'],
                "regime_col": cfg['regime'],
                "target": target_col,
                "features": features,
                "path": model_path
            }
        
    with open(f"{output_dir}/router_metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)
        
    print(f"\nRegime-Router Training Complete. Models in {output_dir}")

if __name__ == "__main__":
    train_regime_router()
