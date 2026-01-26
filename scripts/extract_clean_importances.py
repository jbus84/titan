
import polars as pl
import pandas as pd
import lightgbm as lgb
import numpy as np
import os
import sys
from datetime import datetime, timezone

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
    from src.strategy.news_filter import NewsFilter
except ImportError:
    print("Run from root")
    sys.exit(1)

def extract_importances():
    print("=== TITAN CLEAN MODEL FEATURE IMPORTANCE (2018-2024) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # 1. APPLY CAUSAL REGIMES (Phase 58 Logic)
    print("Applying Causal Regime Logic...")
    df = df.with_columns([
        ((pl.col("vol_term_structure") > 1.20) & (pl.col("vol_acceleration") > 1.0)).alias("is_HighVelocity"),
        ((pl.col("vol_term_structure").is_between(0.8, 1.20)) & (pl.col("efficiency_ratio_2h") < 0.4)).alias("is_MeanReversion"),
        ((pl.col("vol_term_structure") < 0.8) & (pl.col("efficiency_ratio_2h") > 0.5)).alias("is_SlowDiffusion"),
    ])
    
    labels_df = pl.read_parquet("data/processed/structural_labels.parquet")
    df = df.join(labels_df, on=["pair", "timestamp"], how="left")
    
    pdf = df.to_pandas()
    
    # FILTER TRAIN SET (2018-2024) - The final state of the WFO
    train_end = datetime(2025, 1, 1, tzinfo=timezone.utc)
    train_df = pdf[pdf['timestamp'] < train_end]
    print(f"Training Data: {len(train_df):,} rows (2018-2024)")
    
    # Define Archetypes
    archetypes = [
        {"name": "High Velocity (Trend)", "pair": "GBPUSD", "regime": "is_HighVelocity", "N": 25},
        {"name": "Mean Reversion (Fade)", "pair": "EURGBP", "regime": "is_MeanReversion", "N": 25},
        {"name": "Slow Diffusion (Drift)", "pair": "USDJPY", "regime": "is_SlowDiffusion", "N": 10},
    ]
    
    features = [c for c in trainer.feature_cols if c in train_df.columns]
    
    # Params
    params = {
        'objective': 'multiclass', 'num_class': 3, 'verbosity': -1, 'boosting_type': 'gbdt',
        'n_jobs': -1, 'seed': 42, 'learning_rate': 0.05, 'num_leaves': 20,
        'feature_fraction': 0.7, 'bagging_fraction': 0.7, 'bagging_freq': 5
    }
    
    for arch in archetypes:
        print(f"\n>>> ARCHETYPE: {arch['name']} ({arch['pair']}) <<<")
        
        subset = train_df[(train_df['pair'] == arch['pair']) & (train_df[arch['regime']] == True)]
        if len(subset) < 100:
            print("  Not enough data.")
            continue
            
        print(f"  Samples: {len(subset):,}")
        
        target_col = f"buy_label_st{arch['N']}"
        valid = subset[target_col].notnull()
        X = subset.loc[valid, features].fillna(0)
        y = subset.loc[valid, target_col].astype(int)
        
        clf = lgb.LGBMClassifier(**params)
        clf.fit(X, y)
        
        # Extract Importance
        imp_df = pd.DataFrame({
            'Feature': features,
            'Importance': clf.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        imp_df['Pct'] = imp_df['Importance'] / imp_df['Importance'].sum()
        
        print("  Top 15 Features:")
        for i, r in imp_df.head(15).iterrows():
            print(f"    {r['Feature']:<25} : {r['Importance']:.0f} ({r['Pct']:.1%})")

if __name__ == "__main__":
    extract_importances()
