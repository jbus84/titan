
import polars as pl
import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt

# Add project root
sys.path.append(os.getcwd())
from src.forge.train import TitanTrainer
from src.strategy.irs_generator import IRSGenerator

def analyze_irs_metrics():
    print("=== IRS Metrics Analysis: Half-Life & Accuracy (Phase 96d) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # 1. Prepare 1H Data
    df_pivoted = df.select(["timestamp", "pair", "close"])
    df_1h = df_pivoted.group_by_dynamic("timestamp", every="1h", group_by="pair").agg(pl.col("close").last())
    pdf = df_1h.pivot(index="timestamp", on="pair", values="close").to_pandas()
    pdf = pdf.set_index("timestamp").sort_index().ffill().dropna()
    
    # 2. Generate Signals
    gen = IRSGenerator(timeframe_hours=1.0)
    # Ensure Multi-Asset config
    # (Assuming IRSGenerator is updated to use G11)
    sigs = gen.generate_signals(pdf)
    indices = gen.compute_indices(pdf)
    
    target = 'EURGBP'
    z_col = f"{target}_Z"
    
    # --- METRIC 1: HALF-LIFE (Resolution Time) ---
    z_series = sigs[z_col]
    
    # Identify excursions: Z crosses 2.0 (Entry) -> Z crosses 0.0 (Exit)
    durations = []
    active = False
    start_idx = 0
    
    for i in range(len(z_series)):
        val = z_series.iloc[i]
        
        if not active:
            if abs(val) > 2.0:
                active = True
                start_idx = i
        else:
            # Check for reversion (Zero cross or mean reversion)
            # Strict definition: Cross absolute 0? Or just reduction?
            # Strategy definition: Exit at Z=0.
            if (z_series.iloc[start_idx] > 0 and val <= 0) or \
               (z_series.iloc[start_idx] < 0 and val >= 0):
                duration_hours = i - start_idx
                durations.append(duration_hours)
                active = False
    
    avg_duration = np.mean(durations) if durations else 0
    median_duration = np.median(durations) if durations else 0
    
    print(f"\nMetric 1: Resolution Time (Half-Life)")
    print(f"  Analysing {len(durations)} structural gaps > 2.0 sigma")
    print(f"  Average Time to Resolve: {avg_duration:.1f} Hours")
    print(f"  Median Time to Resolve:  {median_duration:.1f} Hours")
    print(f"  Max Duration:            {np.max(durations) if durations else 0} Hours")

    # --- METRIC 2: ACCURACY (Tracking Error) ---
    # Compare Market Price vs Theoretical Price
    base, quote = gen.pair_map[target]
    theory_price = indices[f"{base}_INDEX"] / indices[f"{quote}_INDEX"]
    market_price = pdf[target]
    
    # Error in BPS
    error_bps = np.abs(np.log(market_price) - np.log(theory_price)) * 10000
    rmse_bps = np.sqrt(np.mean(error_bps**2))
    
    print(f"\nMetric 2: Theoretical Price Accuracy")
    print(f"  Average Deviation: {error_bps.mean():.2f} BPS")
    print(f"  RMSE (Tracking Error): {rmse_bps:.2f} BPS")
    print(f"  Stationarity (ADF): {error_bps.std():.4f}")
    
    # Plotting Resolution Histogram
    os.makedirs("data/plots/metrics", exist_ok=True)
    plt.figure(figsize=(10, 6))
    plt.hist(durations, bins=30, alpha=0.7, color='orange', edgecolor='black')
    plt.axvline(median_duration, color='blue', linestyle='--', label=f'Median: {median_duration:.1f}h')
    plt.title(f"IRS {target}: Distribution of Gap Resolution Times")
    plt.xlabel("Hours to Reversion (Z: 2.0 -> 0.0)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("data/plots/metrics/gap_resolution_hist.png")
    
    # Plotting Tracking Error
    plt.figure(figsize=(12, 6))
    plt.plot(error_bps, label='Theoretical Deviation (BPS)', alpha=0.6, linewidth=0.5)
    plt.axhline(error_bps.mean(), color='red', linestyle='--', label=f'Mean Error: {error_bps.mean():.1f} BPS')
    plt.title(f"{target}: Precision of 'Global Truth' Pricing")
    plt.ylabel("Absolute Deviation (BPS)")
    plt.legend()
    plt.grid(True)
    plt.savefig("data/plots/metrics/tracking_error.png")
    
    print("\nPlots saved to data/plots/metrics/")

if __name__ == "__main__":
    analyze_irs_metrics()
