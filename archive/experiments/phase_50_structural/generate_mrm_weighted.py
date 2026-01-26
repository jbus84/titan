#!/usr/bin/env python3
"""
Generate MRM Report for Weighted Model.
"""
import os
import sys
import joblib
import json
import pandas as pd
import polars as pl
from datetime import datetime, timezone

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.forge.train import TitanTrainer
from src.forge.mrm import MRMReporter

def main():
    print("=== GENERATING MRM REPORT (Weighted) ===")
    
    # 1. Load Meta from latest weighted training
    try:
        with open("models/latest_weighted_meta.json", "r") as f:
            meta = json.load(f)
        print(f"Loaded params from {meta['run_id']}")
    except FileNotFoundError:
        print("Model not trained yet. Please run scripts/train_weights_prod.py first.")
        return

    target_sfx = meta.get('target_suffix', '_5')
    
    # 2. Load Validation Data (2025)
    trainer = TitanTrainer()
    full_df = trainer.load_data()
    # Filter for 2025 onwards
    val_df_pl = full_df.filter(pl.col('timestamp') >= datetime(2025, 1, 1, tzinfo=timezone.utc))
    val_df = val_df_pl.to_pandas()
    
    # 3. Load Models
    print(f"Loading models from {meta['buy_path']}...")
    cand_buy = joblib.load(meta['buy_path'])
    cand_sell = joblib.load(meta['sell_path'])
    scaler = joblib.load(os.path.join(os.path.dirname(meta['buy_path']), "scaler.joblib"))
    
    X_val = val_df[meta['features']].fillna(0)
    X_val_scaled = scaler.transform(X_val)
    
    y_buy = val_df[f"buy_label{target_sfx}"].values
    y_sell = val_df[f"sell_label{target_sfx}"].values
    
    # 4. Generate Report
    reporter = MRMReporter()
    print("\nGenerating MRM Report...")
    
    report_path = reporter.generate_report(
        cand_buy, cand_sell, 
        None, None, # No prod models
        X_val_scaled, y_buy, y_sell, 
        meta, 
        validation_passed=True, 
        val_df=val_df,
        X_val_unscaled=X_val.values,
        scaler=scaler 
    )
    
    print(f"\nSuccess! MRM Report available at: {report_path}")

if __name__ == "__main__":
    main()
