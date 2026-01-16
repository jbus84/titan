import polars as pl
import os

def resample_ticks_to_1min(parquet_path):
    print(f"Resampling {parquet_path} to 1min...")
    df = pl.read_parquet(parquet_path)
    
    # Ensure timestamp
    # Tick data usually has 'timestamp' or 'date_time'.
    # In 'eurusd_2025.parquet' (consolidated), we used `timestamp`.
    
    # Ticks have 'bid', 'ask'. Computed 'mid' = (bid+ask)/2.
    if 'mid' not in df.columns:
        df = df.with_columns(
            ((pl.col('bid') + pl.col('ask')) / 2).alias('mid')
        )
        
    df = df.sort('timestamp')
    
    # Use dynamic grouping
    df_1m = df.group_by_dynamic('timestamp', every='1m').agg([
        pl.col('mid').first().alias('open'),
        pl.col('mid').max().alias('high'),
        pl.col('mid').min().alias('low'),
        pl.col('mid').last().alias('close'),
        pl.count().alias('tick_volume')
    ])
    return df_1m

def align_eur():
    print("Aligning EUR Futures and Spot...")
    
    # Load Futures
    fut_path = "data/eur_futures.parquet"
    if not os.path.exists(fut_path):
        raise FileNotFoundError("Run process_databento.py first!")
        
    fut = pl.read_parquet(fut_path)
    # Rename cols
    # They are named 'eur_futures_close' etc.
    fut = fut.select([
        pl.col('timestamp'),
        pl.col('close').alias('futures_close'),
        pl.col('volume').alias('futures_vol')
    ])
    
    # Load Spot
    spot_path = "data/eurusd_2025.parquet"
    spot_1m = resample_ticks_to_1min(spot_path)
    spot_1m = spot_1m.select([
        pl.col('timestamp'),
        pl.col('close').alias('spot_close')
    ])
    
    # Join
    # Full join or Inner? DTW needs continuous data. Inner is safer for overlap.
    aligned = fut.join(spot_1m, on='timestamp', how='inner')
    aligned = aligned.sort('timestamp')
    
    out_path = "data/aligned_eurusd.parquet"
    print(f"Saving {len(aligned)} aligned rows to {out_path}...")
    aligned.write_parquet(out_path)
    
    # Print Range
    print(aligned.select(pl.col('timestamp').min(), pl.col('timestamp').max()))

if __name__ == "__main__":
    align_eur()
