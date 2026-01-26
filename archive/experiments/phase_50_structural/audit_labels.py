
import pandas as pd
import numpy as np
import polars as pl
import os
import sys

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
except ImportError:
    print("Run from root")
    sys.exit(1)

def audit_labels():
    print("=== Auditing Label Parameters ===")
    trainer = TitanTrainer()
    df = trainer.load_data()
    pdf = df.to_pandas()
    
    # Check for vel_5 target consistency
    target = 'buy_label_5'
    if target in pdf.columns:
        print(f"Auditing '{target}'...")
        # Check WR
        wr = (pdf[target] == 1).mean()
        lr = (pdf[target] == 0).mean()
        tr = (pdf[target] == 2).mean()
        print(f"  Raw Stats: Win={wr:.1%}, Loss={lr:.1%}, Time={tr:.1%}")
        
        # If it's 1:1, Win Rate should be < 50% usually.
        # If Win Rate is 70%+, it's asymmetric.
        if wr > 0.6:
            print(f"  VERDICT: '{target}' is ASYMMETRIC (Wide Stops).")
        else:
            print(f"  VERDICT: '{target}' looks roughly SYMMETRIC.")
            
    # Check for 10
    target10 = 'buy_label_10'
    if target10 in pdf.columns:
        print(f"\nAuditing '{target10}'...")
        wr = (pdf[target10] == 1).mean()
        print(f"  Win Rate: {wr:.1%}")

if __name__ == "__main__":
    audit_labels()
