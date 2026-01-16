import polars as pl
import os
import glob
import sys

def resample_dataset():
    print("Initializing Global Dataset Resampler (Tick -> 15m)...")
    
    # Source and Target
    # Note: We use the absolute path provided by user + 'data/tick' mapping
    source_root = '/Users/danielfisher/repositories/forex-directional-forecasting/data/tick'
    output_dir = 'data/15m'
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Discover Pairs
    # Structure: source_root/PAIR/PAIR_YYYYMM_ticks.parquet
    # We walk the directory to find pair folders
    
    if not os.path.exists(source_root):
        print(f"Error: Source root not found: {source_root}")
        return

    # Helper: Get standard 15m resample
    def process_month(file_path):
        try:
            df = pl.read_parquet(file_path)
            
            # Standardization
            cols = df.columns
            if 'ts' in cols: df = df.rename({'ts': 'timestamp'})
            if 'ts_event' in cols: df = df.rename({'ts_event': 'timestamp'})
            
            # Mid Price
            if 'mid' not in cols:
                if 'bid' in cols and 'ask' in cols:
                    df = df.with_columns(((pl.col('bid') + pl.col('ask')) / 2).alias('mid'))
                elif 'price' in cols:
                     df = df.with_columns(pl.col('price').alias('mid'))
                else: 
                     return None
            
            # Resample
            # 15m Bars
            resampled = (
                df.lazy()
                .sort('timestamp')
                .group_by_dynamic('timestamp', every='15m')
                .agg([
                    pl.col('mid').first().alias('open'),
                    pl.col('mid').max().alias('high'),
                    pl.col('mid').min().alias('low'),
                    pl.col('mid').last().alias('close'),
                    pl.col('mid').count().alias('tick_count')
                ])
                .collect()
            )
            return resampled
            
        except Exception as e:
            print(f"    Failed to process {os.path.basename(file_path)}: {e}")
            return None

    # Discover Subdirectories
    pairs = [d for d in os.listdir(source_root) if os.path.isdir(os.path.join(source_root, d)) and not d.startswith('.')]
    pairs.sort()
    
    print(f"Found {len(pairs)} Pairs in source: {pairs}")
    
    for pair in pairs:
        print(f"\n--- Processing {pair} ---")
        
        # Find all parquet files for this pair
        pair_dir = os.path.join(source_root, pair)
        files = glob.glob(os.path.join(pair_dir, "*_ticks.parquet"))
        files.sort()
        
        if not files:
            print(f"  No parquet files found for {pair}.")
            continue
            
        print(f"  Found {len(files)} monthly files. Processing...")
        
        # Accumulate chunks
        chunks = []
        for f in files:
            # print(f"    {os.path.basename(f)}...", end='\r')
            chunk = process_month(f)
            if chunk is not None and len(chunk) > 0:
                chunks.append(chunk)
                
        if chunks:
            # Concatenate
            full_df = pl.concat(chunks).sort('timestamp').unique(subset=['timestamp'])
            
            # Save
            out_path = os.path.join(output_dir, f"{pair}_15m.parquet")
            full_df.write_parquet(out_path)
            
            # Stats
            start = full_df['timestamp'].min()
            end = full_df['timestamp'].max()
            print(f"  Saved {out_path}")
            print(f"  Bars: {len(full_df):,} | Range: {start} to {end}")
        else:
            print("  No valid data extracted.")

if __name__ == "__main__":
    resample_dataset()
