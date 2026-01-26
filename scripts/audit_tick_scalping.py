
import polars as pl
import pandas as pd
import numpy as np
import os
import sys

# Add project root
sys.path.append(os.getcwd())

def audit_tick_scalping():
    print("=== TICK SCALPING AUDIT (H=100 Ticks) ===")
    
    fs = [
        "data/eurusd/EURUSD_202501_ticks.parquet",
        "data/eurusd/EURUSD_202502_ticks.parquet"
    ]
    
    # Load 2 months
    dfs = []
    for f in fs:
        if os.path.exists(f):
            dfs.append(pl.read_parquet(f))
            
    if not dfs:
        print("No data found.")
        return
        
    df = pl.concat(dfs)
    print(f"Loaded {len(df):,} ticks.")
    
    # FEATURE ENGINEERING
    # 1. Quote Velocity: Ticks in last 60s?
    # Hard to do "Time" rolling in Polars efficiently on variable ticks without ensuring sorted/upsampled.
    # Let's use "Tick" windows.
    
    print("Engineering Micro-Features...")
    df = df.sort("timestamp").with_columns([
        # Return over last 100 ticks
        (pl.col("mid") / pl.col("mid").shift(100) - 1).alias("ret_100t"),
        
        # Volatility: Std Dev of returns over last 100 ticks
        # Approx with Rolling Std
        (pl.col("log_return").rolling_std(window_size=100)).alias("vol_100t"),
        
        # Target: Return over NEXT 100 ticks
        (pl.col("mid").shift(-100) / pl.col("mid") - 1).alias("target_ret_100t"),
        
        # Spread
        pl.col("spread").alias("spread_val")
    ])
    
    df = df.drop_nulls()
    pdf = df.to_pandas()
    
    # EVALUATION
    # Can we find a subset where Target Return > 5bps?
    # 5bps = 0.0005
    
    print(f"Evaluating {len(pdf):,} samples...")
    
    # Binning
    pdf['vol_bin'] = pd.qcut(pdf['vol_100t'], 10, labels=False)
    pdf['spread_bin'] = pd.qcut(pdf['spread_val'], 5, labels=False)
    
    # Metrics
    # Can we find direction?
    # Simple Momentum Strategy: If ret_100t > 0, Buy.
    
    print("\n[Momentum Test: Follow the Micro-Trend]")
    pdf['pred_dir'] = np.sign(pdf['ret_100t'])
    pdf['target_dir'] = np.sign(pdf['target_ret_100t'])
    
    acc = np.mean(pdf['pred_dir'] == pdf['target_dir'])
    print(f"Global Directional Accuracy (100t -> 100t): {acc:.2%}")
    
    print("\n[High Volatility Subset]")
    high_vol = pdf[pdf['vol_bin'] == 9] # Top 10% Vol
    acc_hv = np.mean(high_vol['pred_dir'] == high_vol['target_dir'])
    print(f"High Vol Accuracy: {acc_hv:.2%}")
    
    print("\n[Target Magnitude Analysis]")
    # How often does the price move 5bps in 100 ticks?
    # 5bps = 0.0005
    hits = np.abs(pdf['target_ret_100t']) > 0.0005
    print(f"Prob of >5bps Move in 100 ticks: {np.mean(hits):.2%}")
    
    # If we hold for 1000 ticks?
    # (Just an estimate, we don't have shift(-1000) calc above)

if __name__ == "__main__":
    audit_tick_scalping()
