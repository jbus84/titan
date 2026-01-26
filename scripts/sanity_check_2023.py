
import polars as pl
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta, timezone
import sys
import os

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
    import src.core.ftmo_config as ftmo_cfg
except ImportError:
    print("Run from root")
    sys.exit(1)

def sanity_check_2023():
    print("=== SANITY CHECK: AUDITING IN-SAMPLE (2023) ===")
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Target: 2023 (Last year of Training Data)
    start_dt = datetime(2023, 1, 1, tzinfo=timezone.utc)
    end_dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
    
    pdf = df.filter((pl.col('timestamp') >= start_dt) & 
                    (pl.col('timestamp') < end_dt)).to_pandas()
    
    print(f"Data Rows: {len(pdf):,}")
    
    # Check Model: vel_20 (BUY only for speed)
    print("Loading vel_20_buy...")
    model = joblib.load("models/production_cascade/vel_20_buy.joblib")
    
    # Feature Check
    feats = model.feature_name_
    print(f"Model expects {len(feats)} features.")
    missing = [f for f in feats if f not in pdf.columns]
    if missing:
        print(f"CRITICAL: Missing features in PDF: {missing}")
        return

    X = pdf[feats].fillna(0)
    probs = model.predict_proba(X)[:, 1]
    
    pdf['prob'] = probs
    
    # Logic: High Vel, Spread Gate, T=0.55 (High Conviction to see if it works)
    t = 0.52
    
    # Regime Mask (High Vel)
    r_mask = (pdf['avg_dur_5bps'] <= 3.3) & (pdf['avg_dur_3bps'] <= 2.5)
    pip_val = pdf['pair'].apply(lambda x: 0.01 if 'JPY' in x else 0.0001)
    s_mask = (pdf['avg_spread'] / pip_val <= 1.2)
    
    mask = r_mask & s_mask & (pdf['prob'] >= t)
    signals = pdf[mask].copy()
    
    print(f"Signals Found: {len(signals)}")
    
    # Label Check (Fastest way to verify IS performance)
    # The 'buy_label_20' column already has the ground truth result (0=SL, 1=TP, 2=Time)
    # This is much faster than tick simulation and proves if the model "learned" the labels.
    
    if 'buy_label_20' in signals.columns:
        print("\n--- LABEL VERIFICATION (Model vs Ground Truth) ---")
        counts = signals['buy_label_20'].value_counts()
        print(counts)
        tp = counts.get(1.0, 0)
        sl = counts.get(0.0, 0)
        time = counts.get(2.0, 0)
        total = tp + sl + time
        if total > 0:
            print(f"TP: {tp} ({tp/total:.1%})")
            print(f"SL: {sl} ({sl/total:.1%})")
            print(f"Time: {time} ({time/total:.1%})")
            print(f"Win Rate (TP / (TP+SL)): {tp/(tp+sl):.1%}")
    else:
        print("buy_label_20 not compliant")

if __name__ == "__main__":
    sanity_check_2023()
