
import os
import sys
import polars as pl
import pandas as pd
import lightgbm as lgb
import joblib
import json

# Add project root to sys.path
sys.path.append(os.getcwd())
from src.forge.train import TitanTrainer

def get_regime_mask(df_pd, regime_name):
    # Regime 1: High Velocity (Aggressive Trend)
    if regime_name == "High Velocity":
        return (df_pd['avg_dur_5bps'] < 3.3) & (df_pd['avg_dur_3bps'] < 2.5)
    # Regime 2: Mean Reversion (The Fade)
    elif regime_name == "Mean Reversion":
        return (df_pd['avg_dur_5bps'] >= 3.3) & (df_pd['avg_dur_5bps'] <= 4.3) & \
               (df_pd['avg_dur_3bps'] >= 2.0) & (df_pd['avg_dur_3bps'] <= 2.5)
    return pd.Series([False]*len(df_pd), index=df_pd.index)

def train_production_cascade():
    print("=== PRODUCTION TRAINING: CASCADE ENSEMBLE ===")
    print(">>> STRICT OOS MODE: Training Data < 2024-01-01 <<<")
    from datetime import datetime, timezone
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # ENFORCE OOS CUTOFF (Train on 2018-2023 only)
    # Assuming timestamp is UTC. If naive, we might need to adjust, but usually it's timezone aware in this pipeline.
    # We will use string comparison for safety if needed, or timestamp object.
    # The pipeline uses UTC.
    cutoff = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    original_rows = len(df)
    df = df.filter(pl.col('timestamp') < cutoff)
    print(f"OOS Filter Applied: Dropped {original_rows - len(df):,} rows (2024+ data). Remaining: {len(df):,}")
    
    pdf = df.to_pandas()
    
    # Configuration for the Ensemble
    # We will train 8 Models (Explicit BUY and SELL for each):
    # - vel_20_buy / vel_20_sell
    # - vel_10_buy / vel_10_sell
    # - vel_5_buy  / vel_5_sell
    # - rev_5_buy  / rev_5_sell
    
    models_config = [
        {"name": "vel_20_buy",  "regime": "High Velocity", "target": "buy_label_20"},
        {"name": "vel_20_sell", "regime": "High Velocity", "target": "sell_label_20"},
        {"name": "vel_10_buy",  "regime": "High Velocity", "target": "buy_label_10"},
        {"name": "vel_10_sell", "regime": "High Velocity", "target": "sell_label_10"},
        {"name": "vel_5_buy",   "regime": "High Velocity", "target": "buy_label_5"},
        {"name": "vel_5_sell",  "regime": "High Velocity", "target": "sell_label_5"},
        {"name": "rev_5_buy",   "regime": "Mean Reversion", "target": "buy_label_5"},
        {"name": "rev_5_sell",  "regime": "Mean Reversion", "target": "sell_label_5"},
    ]
    
    # Common Params (optimized from previous runs ideally, or robust defaults)
    params = {
        'objective': 'multiclass',
        'num_class': 3,
        'verbosity': -1,
        'boosting_type': 'gbdt',
        'n_jobs': -1,
        'seed': 42,
        'learning_rate': 0.05,
        'num_leaves': 31,
        'feature_fraction': 0.9,
    }
    
    features = [c for c in trainer.feature_cols if c in pdf.columns]
    
    metadata = {}
    
    output_dir = "models/production_cascade"
    os.makedirs(output_dir, exist_ok=True)
    
    for cfg in models_config:
        print(f"\nTraining Model: {cfg['name']} ({cfg['regime']} -> {cfg['target']})...")
        
        # 1. Filter Data
        mask = get_regime_mask(pdf, cfg['regime'])
        train_df = pdf[mask]
        
        if len(train_df) < 1000:
            print(f"  Gap Warning: Only {len(train_df)} samples. Skipping.")
            continue
            
        print(f"  Training Samples: {len(train_df):,}")
        
        # 2. Prepare XY
        target_col = cfg['target']
        if target_col not in train_df:
            # Try suffix match
            suffix = target_col.split('_')[-1]
            prefix = "buy_label" if "buy" in target_col else "sell_label"
            target_col = f"{prefix}_{suffix}"
            if target_col not in train_df:
                print(f"  Target {cfg['target']} not found!")
                continue
        
        # Map labels to 0=SL, 1=TP, 2=Timeout
        # Already pre-cleaned in labels.parquet
        y = train_df[target_col].astype(int)
        valid_idx = train_df[target_col].notnull()
        X = train_df.loc[valid_idx, features]
        y = y[valid_idx]
        
        # 3. Train
        clf = lgb.LGBMClassifier(**params)
        clf.fit(X, y)
        
        # 4. Save
        model_path = f"{output_dir}/{cfg['name']}.joblib"
        joblib.dump(clf, model_path)
        print(f"  Saved to {model_path}")
        
        metadata[cfg['name']] = {
            "regime": cfg['regime'],
            "target": target_col,
            "side": "BUY" if "buy" in cfg['name'] else "SELL",
            "features": features,
            "path": model_path
        }
    
    # Save Metadata
    with open(f"{output_dir}/cascade_metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)
        
    print(f"\nTraining Complete. Metadata saved to {output_dir}/cascade_metadata.json")

if __name__ == "__main__":
    train_production_cascade()
