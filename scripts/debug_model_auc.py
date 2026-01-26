
import sys
import os
import joblib
import pandas as pd
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
except ImportError:
    print("Run from root")
    sys.exit(1)

def debug_auc():
    print("=== Debugging Model AUC (ROC) ===")
    trainer = TitanTrainer()
    df = trainer.load_data()
    # 2025 OOS
    df = df.filter(pl.col('timestamp') >= pd.to_datetime("2025-01-01").tz_localize("UTC"))
    pdf = df.to_pandas()
    
    model_dir = "models/production_cascade"
    models = [
        {"name": "vel_10", "target": "buy_label_10"},
        {"name": "vel_5", "target": "buy_label_5"},
        {"name": "rev_5", "target": "buy_label_5"}
    ]
    
    for m in models:
        fpath = os.path.join(model_dir, f"{m['name']}.joblib")
        if not os.path.exists(fpath): continue
        
        clf = joblib.load(fpath)
        print(f"\nModel: {m['name']}")
        
        # Get feats
        feats = clf.feature_name_
        X = pdf[feats].fillna(0)
        
        # Check if target exists in pdf
        target = m['target']
        # If target suffix missing, try default
        if target not in pdf.columns:
             # Try mapping buy_label to name
             # ...
             # Actually, trainer.load_data() should have buy_label, sell_label, plus suffixes?
             # Let's check columns
             label_cols = [c for c in pdf.columns if 'label' in c]
             print(f"  Available Labels: {label_cols}")
             # Pick the best match
             if target not in pdf.columns:
                 print(f"  ERROR: Label {target} missing.")
                 continue
        
        y_true = (pdf[target] == 1).astype(int)
        probs = clf.predict_proba(X)[:, 1]
        
        auc = roc_auc_score(y_true, probs)
        print(f"  AUC: {auc:.4f} (Expecting > 0.5 for winning strategy)")
        
if __name__ == "__main__":
    debug_auc()
