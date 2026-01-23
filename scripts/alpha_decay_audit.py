
import os
import sys
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta
import json
import polars as pl

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.forge.train import TitanTrainer
import src.core.titan_config as cfg

def run_decay_audit():
    trainer = TitanTrainer()
    full_df = trainer.load_data()
    
    # 1. BASELINE: Static Model (Trained up to end of 2024)
    print("Training Static Baseline (End of 2024)...")
    base_meta = trainer.train_candidate(dataset_end_date="2025-01-01")
    base_buy = joblib.load(base_meta['buy_path'])
    base_sell = joblib.load(base_meta['sell_path'])
    base_scaler = joblib.load(os.path.join(os.path.dirname(base_meta['buy_path']), 'scaler.joblib'))
    
    # Define 2025 Months (UTC aware)
    months = pd.date_range(start="2025-01-01", end="2026-01-01", freq="ME", tz='UTC')
    
    results = []
    threshold = 0.70 # Use 0.70 as the benchmark hurdle
    
    # 2. RUN AUDIT
    for i in range(len(months)-1):
        test_start = months[i].replace(day=1)
        test_end = months[i+1].replace(day=1)
        month_label = test_start.strftime("%Y-%m")
        
        print(f"\n--- Auditing: {month_label} ---")
        
        # Slice test data
        # Ensure timestamp is UTC for comparison
        test_pdf = full_df.filter(
            (pl.col('timestamp') >= test_start) & 
            (pl.col('timestamp') < test_end)
        ).to_pandas()
        
        if len(test_pdf) == 0:
            print(f"No data for {month_label}")
            continue
            
        X_test = test_pdf[base_meta['features']].fillna(0)
        y_buy_true = (test_pdf['buy_label'] == 1).astype(int)
        
        # A. Static Evaluation
        X_static = base_scaler.transform(X_test)
        p_static = base_buy.predict_proba(X_static)[:, 1]
        
        static_mask = p_static >= threshold
        static_wr = y_buy_true[static_mask].mean() if static_mask.any() else 0
        static_vol = static_mask.sum()
        
        # B. Walk-Forward Retraining
        print(f"Retraining for {month_label} (Up to {test_start.strftime('%Y-%m-%d')})...")
        wf_meta = trainer.train_candidate(dataset_end_date=test_start.strftime("%Y-%m-%d"))
        wf_buy = joblib.load(wf_meta['buy_path'])
        wf_scaler = joblib.load(os.path.join(os.path.dirname(wf_meta['buy_path']), 'scaler.joblib'))
        
        X_wf = wf_scaler.transform(X_test)
        p_wf = wf_buy.predict_proba(X_wf)[:, 1]
        
        wf_mask = p_wf >= threshold
        wf_wr = y_buy_true[wf_mask].mean() if wf_mask.any() else 0
        wf_vol = wf_mask.sum()
        
        results.append({
            "Month": month_label,
            "Static_WR": static_wr,
            "Static_Vol": static_vol,
            "WF_WR": wf_wr,
            "WF_Vol": wf_vol
        })
        
        print(f"Static: {static_wr:.1%} | WF: {wf_wr:.1%}")

    # 3. REPORTING
    report_df = pd.DataFrame(results)
    print("\n=== ALPHA DECAY VS WALK-FORWARD RETRAINING ===")
    print(report_df.to_string())
    
    avg_static = report_df['Static_WR'].mean()
    avg_wf = report_df['WF_WR'].mean()
    print(f"\nAverage Static Win Rate (2025): {avg_static:.1%}")
    print(f"Average Walk-Forward Win Rate (2025): {avg_wf:.1%}")

if __name__ == "__main__":
    run_decay_audit()
