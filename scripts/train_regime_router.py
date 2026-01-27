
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
    
    # 1. DEFINE REGIMES
    print("Applying Regime Logic...")
    df = df.with_columns([
        ((pl.col("avg_dur_5bps") < 3.3) & (pl.col("avg_dur_3bps") < 2.5)).alias("is_HighVelocity"),
        ((pl.col("avg_dur_5bps").is_between(3.3, 4.3)) & (pl.col("avg_dur_3bps").is_between(2.0, 2.5))).alias("is_MeanReversion"),
        ((pl.col("avg_dur_5bps") > 7.0) | (pl.col("avg_dur_3bps") > 4.0)).alias("is_StickyChop"),
        ((pl.col("avg_dur_5bps").is_between(5.5, 7.0)) & (pl.col("avg_dur_3bps").is_between(3.0, 3.9))).alias("is_SlowDiffusion"),
    ])

    # Load Labels
    labels_df = pl.read_parquet("data/processed/structural_labels.parquet")
    df = df.join(labels_df, on=["pair", "timestamp"], how="left")

    # 2. CONFIG: Phase 64 Specialist Fleet (8.0 BPS Minimum)
    # DEFINITION (Macro Trend N=100 - Phase 76)
    # Pair, RegimeColumn, TargetLookbackN
    fleet_config = [
        ("EURGBP", "is_MeanReversion", 100),
        ("GBPUSD", "is_HighVelocity",  100),
        ("EURUSD", "is_HighVelocity",  100),
        ("USDJPY", "is_SlowDiffusion", 100),
        ("USDCAD", "is_HighVelocity",  100),
        ("USDCHF", "is_StickyChop",    100),
    ]
    
    # 3. STRICT OOS CUTOFF (2018-2023)
    cutoff = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    original_rows = len(df)
    df = df.filter(pl.col('timestamp') < cutoff)
    print(f"OOS Filter Applied: Dropped {original_rows - len(df):,} rows. Training Set: {len(df):,}")
    
    pdf = df.to_pandas()
    
    # Robust Params (Conservative for Specialists - 3-Class Multiclass)
    params = {
        'objective': 'multiclass',
        'num_class': 3,
        'verbosity': -1,
        'boosting_type': 'gbdt',
        'n_jobs': -1,
        'seed': 42,
        'learning_rate': 0.05,
        'num_leaves': 16, # Tightened to prevent over-fitting on small specialist clusters
        'feature_fraction': 0.6,
        'bagging_fraction': 0.7,
        'bagging_freq': 5
    }
    
    features = [c for c in trainer.feature_cols if c in pdf.columns]
    
    output_dir = "models/production/v2_structural"
    os.makedirs(output_dir, exist_ok=True)
    
    metadata = {}
    
    for pair, regime, N in fleet_config:
        cfg = {
            "pair": pair, "regime": regime, "target": N, 
            "name": f"{pair.lower()}_{regime.replace('is_', '').lower()}_st{N}"
        }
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
            
        target_col_buy = f"buy_pind_label_st{cfg['target']}"
        target_col_sell = f"sell_pind_label_st{cfg['target']}"
        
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
