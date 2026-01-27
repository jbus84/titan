
import polars as pl
import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime, timezone

# Add project root
sys.path.append(os.getcwd())
from src.forge.train import TitanTrainer

def debug_twin_signals():
    print("=== Twin Fleet Signal Debug ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Load Labels
    labels_df = pl.read_parquet("data/processed/structural_labels.parquet")
    df = df.join(labels_df, on=["pair", "timestamp"], how="left")
    
    # Filter for 2022
    df_2022 = df.filter(pl.col("timestamp").dt.year() == 2022)
    
    print(f"2022 Rows: {len(df_2022)}")
    
    # Check Target Distributions
    targets = ["target_up_100", "target_dn_100"]
    for t in targets:
        vals = df_2022[t].to_pandas()
        print(f"\nDistribution of {t}:")
        print(vals.describe())
        print(f"  % above 8.0 BPS: {(vals > 8.0).mean():.2%}")
        print(f"  % above 10.0 BPS: {(vals > 10.0).mean():.2%}")
        
    # Check ADX distribution
    adx_vals = df_2022["adx_1d"].to_pandas()
    print(f"\nADX-1d distribution in 2022:")
    print(adx_vals.describe())
    print(f"  % Trend (>35): {(adx_vals > 35).mean():.2%}")

if __name__ == "__main__":
    debug_twin_signals()
