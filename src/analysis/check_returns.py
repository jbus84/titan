import polars as pl
import glob

def check_returns(pair, path, cache_path):
    print(f"Checking {pair} returns...")
    if glob.glob(cache_path):
        df = pl.read_parquet(cache_path)
    else:
        # Load raw if cache missing (shouldn't happen)
        files = glob.glob(path)
        q = pl.scan_parquet(files)
        # ... standard loading/resampling logic (omitted for brevity, assuming cache exists)
        # Actually easiest to just read cache
        print("Cache not found, skipping.")
        return

    # Calculate abs return in BPS
    df = df.with_columns(
        (pl.col('close').pct_change().abs() * 10000).alias('abs_ret_bps')
    )
    
    print(f"Stats for {pair} 15m Returns (bps):")
    print(df['abs_ret_bps'].describe())
    
    # Check count > 40 bps
    count_40 = df.filter(pl.col('abs_ret_bps') > 40).height
    count_20 = df.filter(pl.col('abs_ret_bps') > 20).height
    print(f"Count > 40 bps: {count_40}")
    print(f"Count > 20 bps: {count_20}")

check_returns('XAUUSD', '', 'data/cache_XAUUSD_15m.parquet')
check_returns('GBPUSD', '', 'data/cache_GBPUSD_15m.parquet')
check_returns('USDJPY', '', 'data/cache_USDJPY_15m.parquet')
