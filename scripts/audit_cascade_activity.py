
import os
import sys
import joblib
import polars as pl
import pandas as pd
import numpy as np
from datetime import datetime

# Add project root to sys.path
sys.path.append(os.getcwd())
from src.forge.train import TitanTrainer

def get_regime_mask(df_pd, regime_name):
    if regime_name == "High Velocity":
        return (df_pd['avg_dur_5bps'] < 3.3) & (df_pd['avg_dur_3bps'] < 2.5)
    elif regime_name == "Mean Reversion":
        return (df_pd['avg_dur_5bps'] >= 3.3) & (df_pd['avg_dur_5bps'] <= 4.3) & \
               (df_pd['avg_dur_3bps'] >= 2.0) & (df_pd['avg_dur_3bps'] <= 2.5)
    return pd.Series([False]*len(df_pd), index=df_pd.index)

def audit_activity():
    print("=== CASCADE MODEL ACTIVITY AUDIT ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    pdf = df.to_pandas()
    pdf['timestamp'] = pd.to_datetime(pdf['timestamp']).dt.tz_localize(None)
    
    # Test Set Only
    cut_off = datetime(2024, 6, 1).replace(tzinfo=None)
    test_mask = pdf['timestamp'] >= cut_off
    test_df = pdf[test_mask].copy()
    
    duration_days = (test_df['timestamp'].max() - test_df['timestamp'].min()).days
    print(f"Test Period: {test_df['timestamp'].min().date()} to {test_df['timestamp'].max().date()} ({duration_days} days)")
    
    # Models to check
    # Define (Model Name, Regime, Target Col, Optimal Threshold)
    # Thresholds derived from Prototype Phase
    models = [
        # Model, Regime, Target, Threshold
        ("vel_20", "High Velocity", "buy_label_20", 0.60), 
        ("vel_10", "High Velocity", "buy_label_10", 0.52), 
        ("vel_5",  "High Velocity", "buy_label_5",  0.60), # User Request: High Precision Mode
        ("rev_5",  "Mean Reversion", "buy_label_5", 0.56),
    ]
    
    results = []
    
    model_dir = "models/production_cascade"
    features = [c for c in trainer.feature_cols if c in pdf.columns]
    
    for m_name, regime, target_col, threshold in models:
        print(f"\nAuditing {m_name}...")
        
        # Load Model
        path = f"{model_dir}/{m_name}.joblib"
        if not os.path.exists(path):
            print(f"  Missing model file: {path}")
            continue
            
        clf = joblib.load(path)
        
        # Filter Data
        r_mask = get_regime_mask(test_df, regime)
        subset = test_df[r_mask].copy()
        
        if len(subset) == 0:
            print("  No samples in test set for this regime.")
            continue
            
        # Predict
        # Use simple predict_proba
        # Ensure features
        X = subset[features]
        # Handle NaNs? LightGBM handles them.
        
        probs = clf.predict_proba(X)
        win_probs = probs[:, 1]
        
        # Apply Threshold
        # Try a mini-sweep to show the user the trade-off if requested, 
        # but here we stick to the "Configured" threshold.
        # Check if 20bps is better at lower th?
        
        # If Vel_20, maybe show multiple?
        # Let's just use the defined one for the table.
        
        trades_idx = np.where(win_probs > threshold)[0]
        n_trades = len(trades_idx)
        
        # Calculate Stats
        # Actual Outcome
        # Fix target col name
        if target_col not in subset.columns:
             # Try double suffix
             sfx = target_col.split('_')[-1]
             target_col = f"buy_label_{sfx}_{sfx}"
        
        y_true = subset[target_col].values
        y_sel = y_true[trades_idx]
        
        n_wins = sum(y_sel == 1)
        precision = n_wins / n_trades if n_trades > 0 else 0.0
        
        trades_per_day = n_trades / duration_days
        
        results.append({
            "Model": m_name,
            "Regime": regime,
            "Target (BPS)": target_col.split('_')[-1],
            "Threshold": threshold,
            "Total Trades": n_trades,
            "Trades/Day": trades_per_day,
            "Precision": precision
        })
        
        print(f"  Trades: {n_trades} | Prec: {precision:.1%} | Freq: {trades_per_day:.1f}/day")
        
    print("\n=== FINAL ACTIVITY BREAKDOWN ===")
    res_df = pd.DataFrame(results)
    print(res_df.to_string(index=False, float_format="%.2f"))

if __name__ == "__main__":
    audit_activity()
