
import os
import sys
import polars as pl
import numpy as np
from datetime import datetime

# Add project root to sys.path
sys.path.append(os.getcwd())
from src.forge.train import TitanTrainer

def run_eda():
    print("=== EDA: dir_cum_sum_reset bucket analysis ===")
    trainer = TitanTrainer()
    
    # Load all available data
    # Note: load_data() already does some filtering/processing
    df = trainer.load_data()
    
    # Ensure dir_cum_sum_reset exists
    if 'dir_cum_sum_reset' not in df.columns:
        print("Error: dir_cum_sum_reset not found in columns.")
        return
        
    # 1. Calculate forward log returns (1-5 bars)
    # Using close price
    print("Calculating forward returns...")
    df = df.sort(['pair', 'timestamp'])
    
    for i in range(1, 6):
        # Forward return: (Price at t+i - Price at t) / Price at t * 10000
        # For small returns, log returns are also fine, but BPS is more intuitive for strategy
        df = df.with_columns([
            ((pl.col('close').shift(-i).over('pair') - pl.col('close')) / pl.col('close') * 10000).alias(f'ret_{i}b')
        ])
        
    # 2. Bucket dir_cum_sum_reset into deciles
    print("Bucketing dir_cum_sum_reset...")
    # Use qcut to get 10 equal-sized buckets
    # Polars qcut returns a series of categories
    # Handle duplicates (common in run-length features)
    try:
        df = df.with_columns([
            pl.col('dir_cum_sum_reset').qcut(10, allow_duplicates=True).alias('bucket')
        ])
    except:
        # Fallback to standard cut if qcut fails entirely
        print("qcut failed, using standard cut")
        df = df.with_columns([
            pl.col('dir_cum_sum_reset').cut(10).alias('bucket')
        ])
    
    # 3. Analyze distributions per bucket
    print("Analyzing distributions...")
    
    # Columns to aggregate
    ret_cols = [f'ret_{i}b' for i in range(1, 6)]
    
    agg_exprs = []
    for col in ret_cols:
        agg_exprs.extend([
            pl.col(col).mean().alias(f'{col}_mean'),
            pl.col(col).std().alias(f'{col}_std'),
            pl.col(col).median().alias(f'{col}_median'),
            pl.col(col).quantile(0.1).alias(f'{col}_q10'),
            pl.col(col).quantile(0.9).alias(f'{col}_q90'),
            pl.col(col).skew().alias(f'{col}_skew'),
        ])
        
    summary = df.group_by('bucket').agg(agg_exprs).sort('bucket')
    
    # Print summaries
    print("\n### Mean Forward Returns (BPS) per Bucket")
    mean_cols = ['bucket'] + [f'ret_{i}b_mean' for i in range(1, 6)]
    print(summary.select(mean_cols))
    
    print("\n### Median Forward Returns (BPS) per Bucket")
    median_cols = ['bucket'] + [f'ret_{i}b_median' for i in range(1, 6)]
    print(summary.select(median_cols))

    print("\n### Skew of Forward Returns per Bucket")
    skew_cols = ['bucket'] + [f'ret_{i}b_skew' for i in range(1, 6)]
    print(summary.select(skew_cols))
    
    # Save full stats
    summary.write_csv("models/dir_cum_sum_eda_stats.csv")
    print("\nFull stats saved to models/dir_cum_sum_eda_stats.csv")

if __name__ == "__main__":
    run_eda()
