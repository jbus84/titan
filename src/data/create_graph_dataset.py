import polars as pl
import numpy as np
from pathlib import Path
from datetime import timedelta

def resample_ticks_to_1min(tick_file, pair_name):
    """Resamples tick data (timestamp, bid, ask) to 1-min OHLCV."""
    print(f"Resampling {pair_name} from {tick_file}...")
    df = pl.read_parquet(tick_file)
    
    # Ensure float types
    df = df.with_columns([
        pl.col('bid').cast(pl.Float64),
        pl.col('ask').cast(pl.Float64),
    ])
    
    # Calculate Mid
    df = df.with_columns(
        ((pl.col('bid') + pl.col('ask')) / 2).alias('price')
    )
    
    # Resample to 1-min
    ohlc = df.sort('timestamp').group_by_dynamic(
        'timestamp', 
        every='1m', 
        period='1m', 
        closed='left'
    ).agg([
        pl.col('price').first().alias(f'{pair_name}_open'),
        pl.col('price').max().alias(f'{pair_name}_high'),
        pl.col('price').min().alias(f'{pair_name}_low'),
        pl.col('price').last().alias(f'{pair_name}_close'),
        pl.col('price').count().alias(f'{pair_name}_ticks'),
        pl.col('spread').mean().alias(f'{pair_name}_spread')
    ])
    
    return ohlc

def load_and_prep_gold_data():
    """Loads and potentially aligns Gold Futures and Spot data."""
    print("Loading Gold data...")
    # Assuming standard names from previous steps
    futures = pl.read_parquet('data/gold.parquet').select([
        pl.col('timestamp'),
        pl.col('open').alias('gc_open'),
        pl.col('high').alias('gc_high'),
        pl.col('low').alias('gc_low'),
        pl.col('close').alias('gc_close'),
        pl.col('volume').alias('gc_volume')
    ])
    
    spot = pl.read_parquet('data/spot.parquet').select([
        pl.col('timestamp'),
        pl.col('open').alias('xau_open'),
        pl.col('high').alias('xau_high'),
        pl.col('low').alias('xau_low'),
        pl.col('close').alias('xau_close'),
        pl.col('volume').alias('xau_volume')
    ])
    
    return futures, spot

def compute_labels(df, horizon_minutes=10):
    """
    Computes 10-minute forward VWAP labels with dynamic volatility threshold.
    
    Logic:
    1. Calculate Forward 10m VWAP
    2. Calculate Rolling 60m Volatility of Spot Gold
    3. Threshold = 0.15 * Rolling Vol
    4. Label = 1 if Return > Threshold, -1 if Return < -Threshold, else 0
    """
    print("Computing interactions and labels...")
    
    # 1. Rolling Volatility (using close-to-close returns)
    # Using 60-minute window
    df = df.with_columns(
        pl.col('xau_close').pct_change().rolling_std(window_size=60).fill_null(0).alias('vol_60m')
    )
    
    # 2. Forward VWAP (Approximation: Mean of next 10 closes for simplicity, or true VWAP if vol available)
    # Since spot volume is often modeled or 0, simple mean of next 10 prices is a robust proxy for VWAP
    # Shifted by -10 to look forward, rolling mean over 10
    
    # To be precise: Forward VWAP is the VWAP of the FUTURE window.
    # We can use a rolling mean shifted back.
    # We want VWAP of [t+1, t+10]
    
    indexer = pl.col('xau_close').shift(-1) # Start at t+1
    
    # We use a simple forward mean for now as 'VWAP' proxy
    # Efficient way: Rolling mean of size 10, shifted by -10 (so window is t+1 to t+10)
    # Note: Shift -10 aligns the window [t+1, t+10] to row t
    
    df = df.with_columns(
        pl.col('xau_close')
        .rolling_mean(window_size=horizon_minutes)
        .shift(-horizon_minutes)
        .alias('fwd_mean_10m')
    )
    
    # 3. Label Calculation
    # Return = (Fwd_Mean / Current_Close) - 1
    df = df.with_columns(
        ((pl.col('fwd_mean_10m') / pl.col('xau_close')) - 1).alias('fwd_ret_10m')
    )
    
    # Dynamic Threshold
    # Default minimum threshold to avoid noise in zero-vol periods
    MIN_Move_BPS = 0.0001 # 1 basis point floor
    
    df = df.with_columns(
        (pl.col('vol_60m') * 0.15).clip(lower_bound=MIN_Move_BPS).alias('dynamic_threshold')
    )
    
    # Create Classes
    df = df.with_columns(
        pl.when(pl.col('fwd_ret_10m') > pl.col('dynamic_threshold')).then(1)
        .when(pl.col('fwd_ret_10m') < -pl.col('dynamic_threshold')).then(-1)
        .otherwise(0)
        .alias('label')
    )
    
    return df

def main():
    # 1. Resample FX
    eur_ticks = 'data/eurusd_2025.parquet'
    jpy_ticks = 'data/usdjpy_2025.parquet'
    
    eur_1m = resample_ticks_to_1min(eur_ticks, 'eur')
    jpy_1m = resample_ticks_to_1min(jpy_ticks, 'jpy')
    
    # 2. Load Gold
    futures, spot = load_and_prep_gold_data()
    
    # 3. Align All
    # Join strategy: Outer join to keep all data, then sort and forward fill
    print("Aligning datasets...")
    
    # Join Gold first
    df = futures.join(spot, on='timestamp', how='outer_coalesce')
    
    # Join FX
    df = df.join(eur_1m, on='timestamp', how='left')
    df = df.join(jpy_1m, on='timestamp', how='left')
    
    # Sort
    df = df.sort('timestamp')
    
    # Forward Fill (FX markets open different hours etc, but we want continuous state)
    # Using 'fill_null_strategy' for polars
    df = df.with_columns(pl.all().forward_fill())
    
    # Drop rows where we don't have Spot Gold (Target)
    df = df.drop_nulls(subset=['xau_close'])
    
    # 4. Compute Features & Labels
    df = compute_labels(df)
    
    # 5. Save
    out_file = 'data/graph_dataset_10min.parquet'
    print(f"Saving to {out_file}...")
    df.write_parquet(out_file)
    
    # Stats
    print("\nDataset Statistics:")
    print(f"Rows: {len(df)}")
    print(f"Date Range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print("\nLabel Distribution:")
    print(df['label'].value_counts().sort('label'))

if __name__ == "__main__":
    main()
