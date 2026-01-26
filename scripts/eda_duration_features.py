
import os
import sys
import polars as pl
import numpy as np
from datetime import datetime

# Add project root to sys.path
sys.path.append(os.getcwd())
from src.forge.train import TitanTrainer

def run_eda():
    print("=== EDA: Duration Feature Bucket Analysis ===")
    trainer = TitanTrainer()
    
    # Load correctly generated data
    df = trainer.load_data()
    
    # 1. Ensure duration features exist
    dur_cols = ['avg_dur_5bps', 'avg_dur_3bps']
    for col in dur_cols:
        if col not in df.columns:
            print(f"Error: {col} not found in columns.")
            return
            
    # 2. Calculate forward returns (1-5 bars)
    print("Calculating forward returns...")
    df = df.sort(['pair', 'timestamp'])
    
    for i in range(1, 6):
        df = df.with_columns([
            ((pl.col('close').shift(-i).over('pair') - pl.col('close')) / pl.col('close') * 10000).alias(f'ret_{i}b')
        ])
        
    # 3. Bucket features
    # Using 5 quintiles for each to keep combination matrix manageable (25 cells)
    print("Bucketing duration features...")
    df = df.with_columns([
        pl.col('avg_dur_5bps').qcut(5).alias('bucket_5bps'),
        pl.col('avg_dur_3bps').qcut(5).alias('bucket_3bps')
    ])
    
    # 4. Analyze distributions per combination
    print("Analyzing combined buckets...")
    
    ret_cols = [f'ret_{i}b' for i in range(1, 6)]
    
    agg_exprs = [pl.len().alias('count')]
    for col in ret_cols:
        agg_exprs.extend([
            pl.col(col).mean().alias(f'{col}_mean'),
            pl.col(col).std().alias(f'{col}_std'),
            pl.col(col).skew().alias(f'{col}_skew'),
        ])
        
    # Group by both buckets
    summary = df.group_by(['bucket_5bps', 'bucket_3bps']).agg(agg_exprs).sort(['bucket_5bps', 'bucket_3bps'])
    
    # Process for display
    # We want a heatmap-like matrix for mean ret_1b
    print("\n### Analysis of avg_dur_5bps vs avg_dur_3bps (1-Bar Mean Return BPS)")
    
    pivot_data = summary.select(['bucket_5bps', 'bucket_3bps', 'ret_1b_mean'])
    # Pivot for visualization
    pivot = pivot_data.collect_schema() # just to check
    
    # Let's print the top combinations by absolute mean return
    top_signals = summary.sort(pl.col('ret_1b_mean').abs(), descending=True).head(10)
    print("\nTop 10 highest-drift bucket combinations (1-Bar):")
    print(top_signals.select(['bucket_5bps', 'bucket_3bps', 'ret_1b_mean', 'ret_1b_skew', 'count']))

    print("\nTop 10 highest-drift bucket combinations (5-Bar):")
    top_signals_5 = summary.sort(pl.col('ret_5b_mean').abs(), descending=True).head(10)
    print(top_signals_5.select(['bucket_5bps', 'bucket_3bps', 'ret_5b_mean', 'ret_5b_skew', 'count']))
    
    # Save full stats
    summary.write_csv("models/duration_eda_stats.csv")
    print("\nFull stats saved to models/duration_eda_stats.csv")

if __name__ == "__main__":
    run_eda()
