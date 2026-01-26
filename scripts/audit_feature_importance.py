
import os
import sys
import polars as pl
import pandas as pd
import lightgbm as lgb
from datetime import datetime
import json

# Add project root to sys.path
sys.path.append(os.getcwd())
from src.forge.train import TitanTrainer

def run_audit():
    print("=== MULTI-TARGET FEATURE IMPORTANCE AUDIT ===")
    trainer = TitanTrainer()
    
    # Load corrected data
    df = trainer.load_data()
    
    # Targets to audit
    targets = ["5", "10", "20", "25", "25_10"]
    available_feats = [f for f in trainer.feature_cols if f in df.columns]
    
    # Prepare results storage
    importance_df = pd.DataFrame(index=available_feats)
    
    # Use simple train/test split for speed in audit (e.g., up to 2024 for train, after for val)
    cut_off = datetime(2024, 1, 1).replace(tzinfo=None)
    # Polars with UTC series needs UTC naive or standard casting
    pdf_train = df.to_pandas()
    mask_train = pd.to_datetime(pdf_train['timestamp']).dt.tz_localize(None) < cut_off
    pdf_train = pdf_train[mask_train]
    
    X_train = pdf_train[available_feats]
    
    params = {
        'objective': 'multiclass',
        'num_class': 3,
        'verbosity': -1,
        'boosting_type': 'gbdt',
        'learning_rate': 0.05,
        'num_leaves': 31,
        'max_depth': -1,
        'n_jobs': -1,
        'seed': 42
    }
    
    for t_sfx in targets:
        target_col = f"buy_label_{t_sfx}"
        print(f"\nTraining model for target: {target_col}...")
        
        # Valid indices (not null)
        mask = pdf_train[target_col].notnull()
        y_train = pdf_train.loc[mask, target_col].astype(int)
        X_train_sub = X_train.loc[mask]
        
        # Train light vanilla model
        clf = lgb.LGBMClassifier(**params)
        clf.fit(X_train_sub, y_train)
        
        # Log importance (Gain)
        importance_df[f"gain_{t_sfx}"] = clf.booster_.feature_importance(importance_type='gain')
        
    # Rank importance across targets
    # Average gain normalized
    importance_df['avg_gain'] = importance_df.mean(axis=1)
    importance_df = importance_df.sort_values(by='avg_gain', ascending=False)
    
    print("\n### Top 20 Features Across Targets (Normalized Gain)")
    print(importance_df.head(20))
    
    # Save results
    importance_df.to_csv("models/feature_importance_audit.csv")
    print("\nFull audit saved to models/feature_importance_audit.csv")

if __name__ == "__main__":
    run_audit()
