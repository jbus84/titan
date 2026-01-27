
import polars as pl
import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime, timezone

# Add project root
sys.path.append(os.getcwd())
from src.forge.train import TitanTrainer

def audit_twin_balance():
    print("=== Twin Fleet Balance Audit ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Load Labels
    labels_df = pl.read_parquet("data/processed/structural_labels.parquet")
    df = df.join(labels_df, on=["pair", "timestamp"], how="left")
    
    # Add ADX
    # This assumes adx_1d is in trainer.load_data() or was pre-computed
    if "adx_1d" not in df.columns:
        print("ADX not found. Regenerating features first?")
        return

    years = [2022]
    for year in years:
        cutoff = datetime(year, 1, 1, tzinfo=timezone.utc)
        train_df = df.filter(pl.col("timestamp") < cutoff)
        
        regimes = {
            "TREND": train_df.filter(pl.col("adx_1d") > 35),
            "CHOP": train_df.filter(pl.col("adx_1d") <= 35)
        }
        
        for name, rdf in regimes.items():
            print(f"\nRegime: {name} (Rows: {len(rdf)})")
            
            # Check Class Balance for EURUSD
            pair_df = rdf.filter(pl.col("pair") == "EURUSD")
            if len(pair_df) == 0: continue
            
            y_buy = pair_df["buy_label_st100"].to_pandas()
            y_sell = pair_df["sell_label_st100"].to_pandas()
            
            print(f"  EURUSD Buy Label (0/1/2) counts:")
            print(y_buy.value_counts(normalize=True))
            
            print(f"  EURUSD Sell Label (0/1/2) counts:")
            print(y_sell.value_counts(normalize=True))

if __name__ == "__main__":
    audit_twin_balance()
