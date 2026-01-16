"""
Script to process JPY Futures and align with Spot for DTW analysis.
"""
import polars as pl
import databento as db
import os
import re

MONTH_CODES = {
    'F': 1, 'G': 2, 'H': 3, 'J': 4, 'K': 5, 'M': 6,
    'N': 7, 'Q': 8, 'U': 9, 'V': 10, 'X': 11, 'Z': 12
}

def parse_expiry(symbol):
    match = re.search(r'([FGHJKMNQUVXZ])(\d)$', symbol)
    if not match:
        return 999999
    month_char = match.group(1)
    year_digit = int(match.group(2))
    year = 2020 + year_digit
    month = MONTH_CODES.get(month_char, 13)
    return year * 100 + month

def process_jpy():
    import pandas as pd
    
    path = "data/jpy_futures.dbn.zst"
    if not os.path.exists(path):
        raise FileNotFoundError("jpy_futures.dbn.zst not found")
        
    print("Processing JPY Futures...")
    stored_data = db.DBNStore.from_file(path)
    df = stored_data.to_df().reset_index()
    
    ts_col = 'ts_event' if 'ts_event' in df.columns else df.select_dtypes(include=['datetime64']).columns[0]
    
    # Filter spreads
    original_len = len(df)
    df = df[~df['symbol'].str.contains('-')]
    print(f"  filtered spreads: {original_len} -> {len(df)}")
    
    # Price sanity (skip, USDJPY is ~0.006)
    df = df[df['close'] > 0]
    
    # Parse expiry and get front contract
    df['expiry_key'] = df['symbol'].apply(parse_expiry)
    df[ts_col] = pd.to_datetime(df[ts_col])
    df = df.sort_values(by=[ts_col, 'expiry_key'])
    deduped = df.drop_duplicates(subset=[ts_col], keep='first')
    print(f"  deduplicated (front contract): {len(df)} -> {len(deduped)}")
    
    # Resample to 1min
    deduped = deduped.set_index(ts_col)
    agg_dict = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
    available_cols = {k: v for k, v in agg_dict.items() if k in deduped.columns}
    df_resampled = deduped.resample('1min').agg(available_cols).dropna()
    df_resampled = df_resampled.reset_index().rename(columns={ts_col: 'timestamp'})
    
    # Save
    pl_df = pl.from_pandas(df_resampled)
    pl_df.write_parquet("data/jpy_futures.parquet")
    print(f"Saved jpy_futures.parquet: {len(pl_df)} rows")
    return pl_df

def resample_ticks_to_1min(parquet_path):
    print(f"Resampling {parquet_path} to 1min...")
    df = pl.read_parquet(parquet_path)
    if 'mid' not in df.columns:
        df = df.with_columns(((pl.col('bid') + pl.col('ask')) / 2).alias('mid'))
    df = df.sort('timestamp')
    df_1m = df.group_by_dynamic('timestamp', every='1m').agg([
        pl.col('mid').first().alias('open'),
        pl.col('mid').max().alias('high'),
        pl.col('mid').min().alias('low'),
        pl.col('mid').last().alias('close'),
        pl.len().alias('tick_volume')
    ])
    return df_1m

def align_jpy():
    print("\nAligning JPY Futures and Spot...")
    
    # Futures
    fut = pl.read_parquet("data/jpy_futures.parquet")
    fut = fut.select([
        pl.col('timestamp'),
        pl.col('close').alias('futures_close'),
        pl.col('volume').alias('futures_vol')
    ])
    
    # Spot
    spot_1m = resample_ticks_to_1min("data/usdjpy_2025.parquet")
    spot_1m = spot_1m.select([
        pl.col('timestamp'),
        pl.col('close').alias('spot_close')
    ])
    
    # Join
    aligned = fut.join(spot_1m, on='timestamp', how='inner')
    aligned = aligned.sort('timestamp')
    
    print(f"Saving {len(aligned)} aligned rows...")
    aligned.write_parquet("data/aligned_usdjpy.parquet")
    print(aligned.select(pl.col('timestamp').min().alias('start'), pl.col('timestamp').max().alias('end')))

if __name__ == "__main__":
    process_jpy()
    align_jpy()
