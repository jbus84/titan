
import polars as pl
import pandas as pd
import numpy as np
import sys
import os
import joblib

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
    from src.forge.mrm_parallel import ParallelMRMReporter
    import src.core.titan_config as cfg
except ImportError:
    print("Run from root")
    sys.exit(1)

def yearly_compare():
    print("=== YEAR-OVER-YEAR PERFORMANCE AUDIT ===")
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # 1. Load Models
    model_dir = "models/production_cascade"
    models = {}
    for m_cfg in cfg.MODELS:
        fpath = os.path.join(model_dir, m_cfg['file'])
        if os.path.exists(fpath):
            models[m_cfg['name']] = joblib.load(fpath)
    
    # 2. Split Data: 2024 vs 2025
    df_2024 = df.filter((pl.col('timestamp') >= pd.to_datetime("2024-01-01").tz_localize("UTC")) & 
                        (pl.col('timestamp') < pd.to_datetime("2025-01-01").tz_localize("UTC")))
    df_2025 = df.filter(pl.col('timestamp') >= pd.to_datetime("2025-01-01").tz_localize("UTC"))
    
    reporter = ParallelMRMReporter()
    
    # 3. Audit 2024
    print("\nAuditing 2024 (Training Period)...")
    path_2024 = reporter.generate(df_2024.to_pandas(), models)
    
    # 4. Audit 2025
    print("\nAuditing 2025 (Forward/OOS)...")
    path_2025 = reporter.generate(df_2025.to_pandas(), models)
    
    print(f"\nAudit Complete.")
    print(f"2024 Report: {path_2024}")
    print(f"2025 Report: {path_2025}")

if __name__ == "__main__":
    yearly_compare()
