
import sys
import os
import joblib
import pandas as pd
import numpy as np
import polars as pl

# Add project root
sys.path.append(os.getcwd())
from src.forge.train import TitanTrainer

def debug_probs():
    print("=== Debugging Model Probability Distributions ===")
    trainer = TitanTrainer()
    df = trainer.load_data()
    # 2025 OOS
    df = df.filter(pl.col('timestamp') >= pd.to_datetime("2025-01-01").tz_localize("UTC"))
    pdf = df.to_pandas()
    
    model_dir = "models/production_cascade"
    models = ["vel_10", "vel_5", "rev_5"]
    
    for m in models:
        fpath = os.path.join(model_dir, f"{m}.joblib")
        if not os.path.exists(fpath): continue
        
        clf = joblib.load(fpath)
        print(f"\nModel: {m}")
        
        # Get feats
        try:
            feats = clf.feature_name_
        except:
            feats = [c for c in pdf.columns if c not in ['timestamp', 'pair', 'open', 'high', 'low', 'close', 'bid', 'ask']]
            
        X = pdf[feats].fillna(0)
        
        # Case A: Raw
        probs_raw = clf.predict_proba(X)[:, 1]
        print(f"  RAW:  min={np.min(probs_raw):.4f}, max={np.max(probs_raw):.4f}, mean={np.mean(probs_raw):.4f}, p75={np.percentile(probs_raw, 75):.4f}")
        
        # Find ANY scaler to test if it "fixes" distribution
        # Let's try to find a scaler that has the same features
        # ...
        
if __name__ == "__main__":
    debug_probs()
