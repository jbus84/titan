
import polars as pl
import os

def process_futures_upsample():
    input_file = "/Users/danielfisher/repositories/goldrush/data/futures.parquet"
    output_10s = "/Users/danielfisher/repositories/goldrush/data/futures_10s.parquet"
    output_30s = "/Users/danielfisher/repositories/goldrush/data/futures_30s.parquet"
    
    print("Loading Futures Data...")
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return

    lf = pl.scan_parquet(input_file)
    
    # Futures columns: ts_event, open, high, low, close, volume...
    # We rename to standard
    lf = lf.rename({"ts_event": "timestamp"})
    
    # Filter to 2025 (matching spot)
    lf = lf.filter(pl.col("timestamp") >= pl.datetime(2025, 1, 1).dt.replace_time_zone("UTC"))
    
    # We will use 'close' price for upsampling
    lf = lf.select(["timestamp", "close"])
    
    # Collect to memory for upsampling
    df = lf.collect()
    df = df.sort("timestamp")
    
    print(f"Base Data: {df.height} rows (1-min)")
    
    # --- 10s Upsample ---
    print("Upsampling to 10s (Forward Fill)...")
    # We use upsammple which inserts rows, then fill_forward
    # Polars upsample requires a sorted datetime index
    
    # NOTE: upsample is stable in recent polars.
    df_10s = df.upsample("timestamp", every="10s").with_columns(
        pl.col("close").forward_fill()
    )
    
    # We need to rename 'close' to 'twap' to match spot schema for the analysis script
    # (Since for futures 1-min, the 'twap' is effectively the bucket price if we treat it as step)
    df_10s = df_10s.rename({"close": "twap"})
    
    # Add dummy open/high/low/close columns if needed, or just keep twap
    # The correl analysis just needs twap.
    
    df_10s.write_parquet(output_10s)
    print(f"Saved 10s Futures: {df_10s.height} rows -> {output_10s}")
    
    # --- 30s Upsample ---
    print("Upsampling to 30s (Forward Fill)...")
    df_30s = df.upsample("timestamp", every="30s").with_columns(
        pl.col("close").forward_fill()
    )
    df_30s = df_30s.rename({"close": "twap"})
    
    df_30s.write_parquet(output_30s)
    print(f"Saved 30s Futures: {df_30s.height} rows -> {output_30s}")

if __name__ == "__main__":
    process_futures_upsample()
