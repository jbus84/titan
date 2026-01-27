
import polars as pl
import pandas as pd
import numpy as np
import os
import sys
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Add project root
sys.path.append(os.getcwd())
from src.forge.train import TitanTrainer

def audit_adaptive_impact():
    print("=== IRS Audit: Fixed vs. Adaptive Labels (Phase 99) ===")
    
    # 1. Load Feature Data (IRS + Market Features)
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Ensure IRS features exist
    if 'EURGBP_Z_score' not in df.columns and 'EURGBP_Z' not in df.columns:
        print("Note: IRS Z-scores might be named differently. Checking...")
        # (Assuming standard names from features_polars or similar)
    
    # 2. Load the NEW Labels (Adaptive)
    adaptive_path = "data/processed/structural_labels.parquet"
    if not os.path.exists(adaptive_path):
        print("Error: Structural labels execution missing. Please run generate_structural_labels.py first.")
        return

    lbl_df = pl.read_parquet(adaptive_path)
    
    # Join Features and Labels
    # Join on pair+timestamp
    # If df is already Polars, use it directly
    df_pl = df
    # Cast timestamp to consistent type if needed
    
    # We focus on EURGBP for the audit
    pair = 'EURGBP'
    feat_df = df_pl.filter(pl.col('pair') == pair)
    feat_df = feat_df.with_columns(pl.col("timestamp").dt.replace_time_zone(None))
    lab_df = lbl_df.filter(pl.col('pair') == pair)
    
    combined = feat_df.join(lab_df, on='timestamp', how='inner')
    
    # 3. Setup Correction: Compare Learnability
    # Target N=20 (approx 4H/Session swing)
    target_adv = "buy_label_st20" # Currently just using Buy side for simplicity in 'learnability' check
    
    # Feature Set
    # Drop non-numeric
    feature_cols = [c for c in combined.columns if c not in ['timestamp', 'pair', 'pair_right', 'symbol', 'date']]
    # Filter only float/int
    feature_cols = [c for c in feature_cols if "label" not in c and "target" not in c and "bps" not in c]
    
    train_df = combined.filter(pl.col('timestamp').dt.year() <= 2024)
    test_df = combined.filter(pl.col('timestamp').dt.year() >= 2025)
    
    X_train = train_df.select(feature_cols).to_pandas()
    y_train = train_df.select(target_adv).to_pandas().values.ravel()
    X_test = test_df.select(feature_cols).to_pandas()
    y_test = test_df.select(target_adv).to_pandas().values.ravel()

    # Model A: Trained on Dynamic Labels (Current State)
    print(f"\nTraining on Adaptive Labels (N=20)...")
    model = xgb.XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)
    
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"  Adaptive Label Accuracy (2025 OOS): {acc:.2%}")
    
    # 4. Feature Importance
    print("\n--- Top 20 Feature Importance (Gain) ---")
    booster = model.get_booster()
    importance = booster.get_score(importance_type='gain')
    sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:20]
    
    for i, (fname, score) in enumerate(sorted_importance):
        print(f"{i+1}. {fname:<30} | {score:.2f}")

    # Find specific IRS feature rank
    target_z = f"{pair}_Z"
    for i, (fname, score) in enumerate(sorted(importance.items(), key=lambda x: x[1], reverse=True)):
        if fname == target_z:
            print(f"\n[FOUND] {target_z} Rank: {i+1} | Gain: {score:.2f}")
            break
    else:
        print(f"\n[WARNING] {target_z} NOT FOUND in importance list (Zero Gain?)")

    # Plot
    features, scores = zip(*sorted_importance)
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(scores)), scores, align='center')
    plt.yticks(range(len(scores)), features)
    plt.xlabel('Gain Importance')
    plt.title('IRS Model Feature Importance (Adaptive Labels)')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig("data/plots/irs_feature_importance.png")
    print("\nFeature Importance Plot saved to data/plots/irs_feature_importance.png")

if __name__ == "__main__":
    audit_adaptive_impact()
