
import os
import sys
import joblib
import pandas as pd
import polars as pl
import numpy as np
from datetime import datetime, timezone

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.forge.train import TitanTrainer
from src.forge.mrm import MRMReporter
import src.core.titan_config as cfg

def main():
    print("=== GENERATING MICRO-SCALPING MRM REPORT (5 BPS) ===")
    trainer = TitanTrainer()
    reporter = MRMReporter()
    
    # 1. Ensure 5 bps Model
    target_sfx = "_5"
    meta = trainer.train_candidate(dataset_end_date="2025-01-01", target_suffix=target_sfx)
    
    # 2. Load Validation Data (2025)
    full_df = trainer.load_data()
    val_df_pl = full_df.filter(pl.col('timestamp') >= datetime(2025, 1, 1, tzinfo=timezone.utc))
    val_df = val_df_pl.to_pandas()
    
    # 3. Predict Probs
    cand_buy = joblib.load(meta['buy_path'])
    cand_sell = joblib.load(meta['sell_path'])
    scaler = joblib.load(os.path.join(os.path.dirname(meta['buy_path']), "scaler.joblib"))
    
    X_val = val_df[meta['features']].fillna(0)
    X_val_scaled = scaler.transform(X_val)
    
    y_buy = val_df[f"buy_label{target_sfx}"].values
    y_sell = val_df[f"sell_label{target_sfx}"].values
    
    # 4. Generate Report
    print("\nGenerating MRM Report...")
    report_path = reporter.generate_report(
        cand_buy, cand_sell, 
        None, None, # No prod models for now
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
