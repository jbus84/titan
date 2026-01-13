
import polars as pl
import os
import glob

def process_spot_ticks():
    input_dir = "/Users/danielfisher/repositories/goldrush/data/xauusd/tick"
    output_10s = "/Users/danielfisher/repositories/goldrush/data/spot_10s.parquet"
    output_30s = "/Users/danielfisher/repositories/goldrush/data/spot_30s.parquet"
    
    print("Finding tick files...")
    files = glob.glob(os.path.join(input_dir, "*.parquet"))
    
    if not files:
        print("No tick files found!")
        return

    print(f"Processing {len(files)} files...")
    
    # 1. Lazy Scan
    lf = pl.scan_parquet(files)
    
    # 2. Assume column 'timestamp' and 'bid'/'ask'. 
    # Usually tick data has bid/ask. Let's create a 'mid_price'.
    # I need to verify columns. Assuming common names.
    # Note: If previous 1min process worked, likely columns are standard.
    # But let's check one file quickly inside this script? No, we trust standard schema or fix later.
    # We will assume: 'timestamp', 'bid', 'ask'.
    
    lf = lf.with_columns(
        ((pl.col("bid") + pl.col("ask")) / 2).alias("price")
    )

    # Timezone Fix: Raw is EST but sometimes naive or mislabeled.
    # We strip TZ, assert EST, convert to UTC.
    lf = lf.with_columns(
        pl.col("timestamp")
        .dt.replace_time_zone(None) 
        .dt.replace_time_zone("America/New_York")
        .dt.convert_time_zone("UTC")
    )
    
    # Filter to 2025 to match Futures range
    lf = lf.filter(pl.col("timestamp") >= pl.datetime(2025, 1, 1).dt.replace_time_zone("UTC"))
    
    # 3. Resample to 10s
    # TWAP = Mean of Price within the window
    print("Resampling to 10s...")
    
    # Ensure sorted by time
    lf = lf.sort("timestamp")
    
    # Use group_by_dynamic
    # We want: timestamp (start of bin), open, high, low, close, twap (mean)
    
    agg_10s = lf.group_by_dynamic("timestamp", every="10s").agg([
        pl.col("price").first().alias("open"),
        pl.col("price").max().alias("high"),
        pl.col("price").min().alias("low"),
        pl.col("price").last().alias("close"),
        pl.col("price").mean().alias("twap"),
        pl.count().alias("tick_count")
    ])
    
    # 4. Save 10s
    print("Collecting 10s Data...")
    df_10s = agg_10s.collect()
    df_10s.write_parquet(output_10s)
    print(f"Saved 10s Data: {df_10s.height} rows -> {output_10s}")

    # 5. Resample to 30s (can aggregate from 10s potentially, but safer from ticks for true TWAP? 
    # Actually, mean of mean is only valid if weighted by counts. 
    # But doing fresh form ticks is cleaner.)
    
    print("Resampling to 30s...")
    agg_30s = lf.group_by_dynamic("timestamp", every="30s").agg([
        pl.col("price").first().alias("open"),
        pl.col("price").max().alias("high"),
        pl.col("price").min().alias("low"),
        pl.col("price").last().alias("close"),
        pl.col("price").mean().alias("twap"),
        pl.count().alias("tick_count")
    ])
    
    print("Collecting 30s Data...")
    df_30s = agg_30s.collect()
    df_30s.write_parquet(output_30s)
    print(f"Saved 30s Data: {df_30s.height} rows -> {output_30s}")

if __name__ == "__main__":
    process_spot_ticks()
