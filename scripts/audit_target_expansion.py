
import polars as pl
import pandas as pd
import glob
import os

def audit_target_expansion():
    print("=== TITAN TARGET EXPANSION AUDIT ===")
    
    # Load Labels
    print("Loading Labels...")
    df = pl.read_parquet("data/processed/structural_labels.parquet")
    
    # Needs prices to convert to BPS (Since target_up_25 is absolute price delta)
    # We'll use a rough price approximation or join. Let's join for accuracy.
    # Actually, we can just look at one major pair (GBPUSD) to demonstrate the physics cleanly.
    
    pair = "GBPUSD"
    print(f"Analyzing Physics for {pair}...")
    
    lbls = df.filter(pl.col("pair") == pair)
    prices = pl.read_parquet(f"data/ml/features_ohlc_realistic/{pair}_ohlc.parquet").select(["timestamp", "close"])
    
    data = lbls.join(prices, on="timestamp", how="left")
    
    # Calculate Target in BPS
    data = data.with_columns([
        (pl.col("target_up_25") / pl.col("close") * 10000).alias("target_bps"),
        pl.col("timestamp").dt.year().alias("year")
    ])
    
    # Group by Year
    stats = data.group_by("year").agg([
        pl.col("target_bps").mean().alias("avg_target"),
        pl.col("target_bps").min().alias("min_target"),
        pl.col("target_bps").max().alias("max_target"),
        pl.col("target_bps").std().alias("std_target")
    ]).sort("year")
    
    print("\n[Audit Result: GBPUSD Structural Breathing]")
    print(f"{'Year':<6} | {'Avg Target (BPS)':<20} | {'Max Target (BPS)':<20}")
    print("-" * 50)
    
    for r in stats.iter_rows(named=True):
        print(f"{r['year']:<6} | {r['avg_target']:<20.2f} | {r['max_target']:<20.2f}")

if __name__ == "__main__":
    audit_target_expansion()
