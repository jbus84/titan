
import polars as pl
import pandas as pd
import joblib
import numpy as np
import os
import sys
from datetime import datetime, timezone
from sklearn.metrics import roc_auc_score

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
except ImportError:
    print("Run from root")
    sys.exit(1)

def audit_leakage():
    print("=== LEAKAGE FORENSIC AUDIT ===")
    
    # 1. Load OOS Data (2025)
    labels_df = pl.read_parquet("data/processed/structural_labels.parquet")
    trainer = TitanTrainer()
    df = trainer.load_data()
    df = df.join(labels_df, on=["pair", "timestamp"], how="left")
    
    start_dt = datetime(2025, 1, 1, tzinfo=timezone.utc)
    pdf = df.filter(pl.col('timestamp') >= start_dt).to_pandas()
    
    specialists = ["eurusd_highvel_st25", "gbpusd_highvel_st25"]
    
    for model_name in specialists:
        print(f"\nAuditing: {model_name}...")
        
        # Load Model
        try:
            m_buy = joblib.load(f"models/router/{model_name}_buy.joblib")
        except:
            print("  Model not found.")
            continue
            
        features = m_buy.feature_name_
        
        # Filter for Pair/Regime
        # (Assuming regime is HighVelocity for these test specialists)
        # Note: In the production audit usdjpy was SlowDiff, but let's just check the pair
        pair = model_name.split('_')[0].upper()
        # Look for the correct label col
        N = model_name.split('_st')[-1]
        target_col = f"buy_label_st{N}"
        
        subset = pdf[pdf['pair'] == pair]
        if len(subset) == 0: continue
        
        X = subset[features].fillna(0)
        y = subset[target_col]
        
        # Filter only for completed trades (W/L) to calculate AUC
        valid = (y == 1.0) | (y == 0.0)
        if valid.sum() < 100:
            print("  Not enough data for AUC check.")
            continue
            
        X_v = X.loc[valid]
        y_v = y.loc[valid].astype(int)
        
        probs = m_buy.predict_proba(X_v)[:, 1]
        auc = roc_auc_score(y_v, probs)
        print(f"  AUC (Completed Trades): {auc:.4f}")
        
        if auc > 0.9:
            print("  WARNING: SUSPICIOUSLY HIGH AUC DETECTED!")
            
        # Feature Importance
        imps = pd.Series(m_buy.feature_importances_, index=features).sort_values(ascending=False).head(5)
        print("  Top Features:")
        print(imps)
        
        # Cross-Correlation Check: Top feature vs Next Bar Return
        top_feat = imps.index[0]
        # Calculate next bar log ret for the subset
        # Wait, the subset is already filtered. Let's look at the raw feature correlations.
        
def check_feature_shift():
    print("\n=== TIMELINE INTEGRITY CHECK ===")
    pair = "EURUSD"
    df = pl.read_parquet(f"data/ml/features_ohlc_realistic/{pair}_ohlc.parquet")
    
    # Check if ROC_1h at time T looks into the future
    # ROC_1h should be (close[T] / close[T-60]) - 1 (if 1min bars)
    # We'll check correlation with future returns.
    
    pdf = df.tail(10000).to_pandas()
    pdf['future_ret'] = pdf['log_ret'].shift(-1)
    
    for feat in ['log_ret', 'roc_1h', 'rsi_14', 'vol_1h']:
        if feat in pdf:
            corr = pdf[feat].corr(pdf['future_ret'])
            print(f"  {feat:10} vs Next Bar Return Corr: {corr:.6f}")
            if abs(corr) > 0.1:
                print(f"  WARNING: High correlation for {feat}! Lookahead suspected.")

if __name__ == "__main__":
    audit_leakage()
    check_feature_shift()
