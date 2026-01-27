
import polars as pl
import pandas as pd
import numpy as np
import os
import sys
from src.strategy.irs_generator import IRSGenerator

# Add project root
sys.path.append(os.getcwd())
from src.forge.train import TitanTrainer

def debug_spike_event():
    print("=== IRS Forensic Analysis: The 'Step 1900' Event ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # 1. Reconstruct Data (same as audit)
    df_pivoted = df.select(["timestamp", "pair", "close"])
    df_1h = df_pivoted.group_by_dynamic("timestamp", every="1h", group_by="pair").agg(pl.col("close").last())
    pdf = df_1h.pivot(index="timestamp", on="pair", values="close").to_pandas()
    pdf = pdf.set_index("timestamp").sort_index().ffill().dropna()
    
    # Index 1900 is roughly 1900 hours into 2025
    # Let's inspect the window around 1900
    target_idx = 1900
    window_radius = 50
    
    if len(pdf) < target_idx:
        print(f"Error: Dataset length {len(pdf)} is shorter than target index {target_idx}")
        return

    center_time = pdf.index[target_idx]
    print(f"Index {target_idx} corresponds to: {center_time}")
    
    # 2. Run Generators
    # Version A: Fiat-only
    gen_fiat = IRSGenerator(timeframe_hours=1.0)
    gen_fiat.currencies = ['USD', 'EUR', 'GBP', 'JPY', 'AUD', 'CAD', 'CHF', 'NZD']
    sigs_fiat = gen_fiat.generate_signals(pdf)
    
    # Version B: Multi-Asset (Full G11)
    gen_multi = IRSGenerator(timeframe_hours=1.0)
    # uses updated class with XAU/XAG/XBR
    sigs_multi = gen_multi.generate_signals(pdf)
    
    target = 'EURGBP'
    
    # 3. Zoom in on the Data
    start_loc = max(0, target_idx - window_radius)
    end_loc = min(len(pdf), target_idx + window_radius)
    
    subset = pdf.iloc[start_loc:end_loc]
    fiat_z = sigs_fiat[f"{target}_Z"].iloc[start_loc:end_loc]
    multi_z = sigs_multi[f"{target}_Z"].iloc[start_loc:end_loc]
    
    # Analyze the Trade
    print("\n--- Event Log (Window +/- 50 hours) ---")
    print(f"{'Time':<25} | {'Price':<8} | {'Fiat Z':<8} | {'Multi Z':<8} | {'XAU':<8} | {'XBR':<8}")
    print("-" * 80)
    
    for i in range(len(subset)):
        ts = subset.index[i]
        price = subset[target].iloc[i]
        fz = fiat_z.iloc[i]
        mz = multi_z.iloc[i]
        xau = subset['XAUUSD'].iloc[i]
        xbr = subset['XBRUSD'].iloc[i] if 'XBRUSD' in subset.columns else 0.0
        
        # Highlight significant divergence
        marker = ""
        if abs(mz) > 2.0 and abs(fz) < 1.5: marker = "<< MULTI ENTRY"
        elif abs(mz) < 0.5 and abs(fz) > 1.0: marker = "<< MULTI EXIT"
        
        # Reducing output: print every 5th bar or if interesting
        if i % 5 == 0 or marker:
            print(f"{str(ts):<25} | {price:.5f}  | {fz:.2f}     | {mz:.2f}     | {xau:.1f}    | {xbr:.1f}   {marker}")

if __name__ == "__main__":
    debug_spike_event()
