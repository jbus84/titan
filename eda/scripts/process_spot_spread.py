
import polars as pl
import glob
import os

# 1. Setup paths
TICK_DIR = "data/xauusd/tick"
OUTPUT_PATH = "eda/spot_spread_1m.parquet"

tick_files = glob.glob(os.path.join(TICK_DIR, "*.parquet"))
tick_files.sort()

print(f"Found {len(tick_files)} tick files.")

if not tick_files:
    print("No tick files found!")
    exit(1)

# 2. Lazy Load and Resample
# We process tick data to get 1-minute statistics:
# - spread_mean: Average bid-ask spread
# - spread_max: Worst case spread in that minute
# - tick_count: Liquidity proxy

print("Scanning and Resampling Tick Data...")

q = (
    pl.scan_parquet(tick_files)
    .sort("timestamp")
    .set_sorted("timestamp")
    .group_by_dynamic("timestamp", every="1m")
    .agg([
        pl.col("spread").mean().alias("spread_mean"),
        pl.col("spread").max().alias("spread_max"),
        pl.col("spread").min().alias("spread_min"),
        pl.col("spread").std().alias("spread_std"),
        pl.len().alias("tick_count")
    ])
)

# 3. Collect and Save
print("Collecting results...")
df_1m = q.collect()

print(f"Resampled Shape: {df_1m.shape}")
print(df_1m.head())

df_1m.write_parquet(OUTPUT_PATH)
print(f"Saved 1-minute spread data to {OUTPUT_PATH}")
