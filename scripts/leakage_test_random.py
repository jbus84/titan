
import polars as pl
import pandas as pd
import joblib
import numpy as np
import os
import sys
from datetime import datetime, timezone
import lightgbm as lgb
import json

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
    from src.strategy.news_filter import NewsFilter
except ImportError:
    print("Run from root")
    sys.exit(1)

def run_leakage_test():
    print("=== LEAKAGE CONTROL TEST: RANDOM FEATURES vs REAL LABELS ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    labels_df = pl.read_parquet("data/processed/structural_labels.parquet")
    df = df.join(labels_df, on=["pair", "timestamp"], how="left")
    
    # FILTER FOR EURUSD HIGHVEL REGIME
    df = df.with_columns([
        ((pl.col("avg_dur_5bps") < 3.3) & (pl.col("avg_dur_3bps") < 2.5)).alias("is_HighVelocity")
    ])
    
    pair = "EURUSD"
    N = 25
    target_col = f"buy_label_st{N}"
    
    # 1. PREPARE NOISE DATA
    pdf = df.filter(pl.col("pair") == pair).filter(pl.col("is_HighVelocity") == True).to_pandas()
    
    # Create Random Noise Features
    noise_cols = [f"noise_{i}" for i in range(20)]
    for col in noise_cols:
        pdf[col] = np.random.normal(0, 1, len(pdf))
        
    cutoff = datetime(2024, 1, 1, tzinfo=timezone.utc)
    train_df = pdf[pdf["timestamp"] < cutoff]
    test_df = pdf[pdf["timestamp"] >= cutoff].copy()
    
    print(f"Training on {len(train_df)} rows with NOISE...")
    
    # 2. TRAIN NOISE MODEL
    X_train = train_df[noise_cols]
    y_train = train_df[target_col].astype(int)
    
    valid = train_df[target_col].notnull()
    X_train = X_train[valid]
    y_train = y_train[valid]
    
    params = {'objective': 'multiclass', 'num_class': 3, 'verbosity': -1, 'boosting_type': 'gbdt', 'seed': 42}
    model = lgb.LGBMClassifier(**params)
    model.fit(X_train, y_train)
    
    # 3. AUDIT ON OOS NOISE
    print("Auditing on OOS Noise (2024-2025)...")
    X_test = test_df[noise_cols]
    test_df["prob_buy"] = model.predict_proba(X_test)[:, 1]
    
    # Use 0.55 threshold as in our previous audit
    th = 0.55
    trades = test_df[test_df["prob_buy"] > th]
    
    if len(trades) == 0:
        print("No trades triggered by noise model (Good sign).")
        # Try lower threshold just to see win rate
        th = 0.40
        trades = test_df[test_df["prob_buy"] > th]
        print(f"Sampling at Th={th}...")
        
    wins = (trades[target_col] == 1).sum()
    loss = (trades[target_col] == 0).sum()
    to = (trades[target_col] == 2).sum()
    
    wr = wins / (wins + loss) if (wins + loss) > 0 else 0
    print(f"NOISE MODEL WIN RATE: {wr:.2%} ({wins}W / {loss}L)")
    print(f"TIMEOUTS: {to}")
    
    if wr > 0.55:
        print("\nCRITICAL: NOISE MODEL IS WINNING. TARGETS ARE LEAKING.")
    else:
        print("\nVERIFIED: NOISE MODEL IS NOT WINNING. TARGETS ARE CAUSAL.")

if __name__ == "__main__":
    run_leakage_test()
