
import sys
import os
import joblib
import pandas as pd
import json
import polars as pl

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.forge.mrm import MRMReporter
from src.strategy.news_filter import NewsFilter
import src.core.titan_config as cfg
from src.forge.train import TitanTrainer

def run_manual_mrm(meta_path):
    print(f"Running Manual MRM on: {meta_path}")
    
    with open(meta_path, 'r') as f:
        meta = json.load(f)
        
    reporter = MRMReporter()
    
    # Load Models and Scaler
    try:
        cand_buy = joblib.load(meta['buy_path'])
        cand_sell = joblib.load(meta['sell_path'])
        cand_scaler_path = os.path.join(os.path.dirname(meta['buy_path']), "scaler.joblib")
        cand_scaler = None
        if os.path.exists(cand_scaler_path):
            cand_scaler = joblib.load(cand_scaler_path)
            print("Candidate Scaler loaded.")
    except Exception as e:
        print(f"Error loading models or scaler: {e}")
        return

    # Mock Prod Models (Optional)
    prod_buy = None
    prod_sell = None
    
    # Load Data
    trainer = TitanTrainer()
    full_df = trainer.load_data()
    
    print("Applying News Filter...")
    news_filter = NewsFilter()
    full_df = news_filter.apply_filter(full_df)
    
    # Exclusions
    excluded = cfg.EXCLUDED_PAIRS
    full_df = full_df.filter(~pl.col('pair').is_in(excluded))
    
    # Strict News Drop
    full_df = full_df.filter(pl.col('news_restricted') == False)
    
    # Validation Set (Post-2025)
    val_df = full_df.filter(pd.to_datetime(full_df['timestamp']) >= pd.to_datetime("2025-01-01")).to_pandas()
    val_df = val_df.reset_index(drop=True) # Ensure clean index for simulations
    X_val = val_df[meta['features']].fillna(0)
    
    # Apply Scaling
    if cand_scaler:
        X_val_scaled = cand_scaler.transform(X_val)
        X_val = pd.DataFrame(X_val_scaled, columns=meta['features'], index=X_val.index)
        print("Features standardized.")
    
    # Targets: Use the true path-dependent labels (1=TP, 0=SL, 2=Timeout)
    # Use target_suffix from meta if available
    suffix = meta.get('target_suffix', '')
    y_buy = (val_df[f'buy_label{suffix}'] == 1).astype(int)
    y_sell = (val_df[f'sell_label{suffix}'] == 1).astype(int)
    
    print(f"Generating report for {len(val_df)} bars...")
    # Generate
    report_path = reporter.generate_report(
        cand_buy, cand_sell, 
        prod_buy, prod_sell, 
        X_val, y_buy, y_sell, 
        meta, validation_passed=True, validation_msg="Manual Re-Run", val_df=val_df
    )
    print(f"Success! Report: {report_path}")
    return report_path

if __name__ == "__main__":
    # Use the most recent candidate meta if none provided
    if len(sys.argv) > 1:
        run_manual_mrm(sys.argv[1])
    else:
        # Find latest
        can_dir = "models/candidates"
        files = [os.path.join(can_dir, f) for f in os.listdir(can_dir) if f.endswith("_meta.json")]
        if not files:
            print("No candidate meta files found.")
        else:
            latest = max(files, key=os.path.getmtime)
            run_manual_mrm(latest)
