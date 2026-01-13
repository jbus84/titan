"""
Phase 1: Futures-Spot Data Alignment
Aligns Gold Futures (GC) and Spot (XAU/USD) data on timestamp.
Calculates basis spread and return correlations.
"""

import polars as pl
import numpy as np

def align_futures_spot():
    print("=== FUTURES-SPOT ALIGNMENT ===")
    
    # Load Data
    futures = pl.read_parquet("data/gold.parquet")
    spot = pl.read_parquet("data/spot.parquet")
    
    print(f"Futures: {futures.shape[0]} rows, {futures['timestamp'].min()} to {futures['timestamp'].max()}")
    print(f"Spot:    {spot.shape[0]} rows, {spot['timestamp'].min()} to {spot['timestamp'].max()}")
    
    # Rename columns for clarity
    futures = futures.rename({
        "open": "futures_open",
        "high": "futures_high",
        "low": "futures_low",
        "close": "futures_close",
        "volume": "futures_volume"
    })
    
    spot = spot.rename({
        "open": "spot_open",
        "high": "spot_high",
        "low": "spot_low",
        "close": "spot_close",
        "volume": "spot_volume"
    })
    
    # Inner Join on Timestamp
    aligned = futures.join(spot, on="timestamp", how="inner")
    print(f"\nAligned: {aligned.shape[0]} rows (Inner Join)")
    
    # Calculate Basis
    aligned = aligned.with_columns([
        (pl.col("futures_close") - pl.col("spot_close")).alias("basis"),
        (pl.col("futures_close").log().diff()).alias("futures_ret"),
        (pl.col("spot_close").log().diff()).alias("spot_ret")
    ])
    
    # Drop nulls from diff
    aligned = aligned.drop_nulls(subset=["futures_ret", "spot_ret"])
    
    # Basic Statistics
    print("\n=== BASIS STATISTICS ===")
    basis_stats = aligned.select([
        pl.col("basis").mean().alias("mean"),
        pl.col("basis").std().alias("std"),
        pl.col("basis").min().alias("min"),
        pl.col("basis").max().alias("max"),
        pl.col("basis").median().alias("median")
    ])
    print(basis_stats)
    
    # Return Correlation
    print("\n=== RETURN CORRELATION ===")
    futures_ret = aligned["futures_ret"].to_numpy()
    spot_ret = aligned["spot_ret"].to_numpy()
    
    correlation = np.corrcoef(futures_ret, spot_ret)[0, 1]
    print(f"Pearson Correlation (Futures vs Spot Returns): {correlation:.4f}")
    
    # Check for any lead/lag at 0 offset
    # Cross-correlation at lag 0
    print(f"\nThis is the 'contemporaneous' correlation.")
    print(f"If close to 1.0, they move together at the same minute.")
    
    # Save aligned data for further analysis
    aligned.write_parquet("data/aligned_futures_spot.parquet")
    print(f"\nSaved aligned data to data/aligned_futures_spot.parquet")
    
    return aligned

if __name__ == "__main__":
    align_futures_spot()
