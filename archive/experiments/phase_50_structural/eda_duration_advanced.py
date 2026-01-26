
import os
import sys
import polars as pl
import numpy as np
from datetime import datetime

# Add project root to sys.path
sys.path.append(os.getcwd())
from src.forge.train import TitanTrainer

def run_advanced_eda():
    print("=== ADVANCED EDA: Duration Feature Dynamics ===")
    trainer = TitanTrainer()
    
    # Load correctly generated data
    df = trainer.load_data()
    
    # 1. Setup buckets (Quintiles)
    print("Preparing buckets...")
    df = df.with_columns([
        pl.col('avg_dur_5bps').qcut(5).alias('bucket_5bps'),
        pl.col('avg_dur_3bps').qcut(5).alias('bucket_3bps')
    ])
    
    # 2. Add Regime Identifiers & State Changes
    df = df.with_columns([
        pl.concat_str([pl.col('bucket_5bps'), pl.col('bucket_3bps')], separator="|").alias('regime')
    ])
    
    # 3. Calculate Hit Rates for 10/10 BPS (Proxy for Strategy Survival)
    # Define a 16-bar window (4 hours)
    print("Calculating 10/10 BPS proxy hit rates...")
    # Outcome: 1 if +10 hit first, 0 if -10 hit first, 0.5 for timeout
    # (Using bid_high for TP and ask_low for SL for a LONG entry)
    df = df.with_columns([
        ((pl.col('bid_high').rolling_max(16).shift(-16).over('pair') - pl.col('ask_close')) / pl.col('ask_close') * 10000).alias('max_gain_10b'),
        ((pl.col('ask_low').rolling_min(16).shift(-16).over('pair') - pl.col('bid_close')) / pl.col('bid_close') * 10000).alias('max_drop_10b')
    ])
    
    df = df.with_columns([
        pl.when(pl.col('max_gain_10b') >= 10.0).then(1.0)
        .when(pl.col('max_drop_10b') <= -10.0).then(0.0)
        .otherwise(0.5).alias('target_proxy')
    ])
    
    # 4. Tail Risk (1st Percentile 5-bar return)
    # 5. Measure Regime Persistence (Average consecutive bars in same regime)
    print("Analyzing regime persistence...")
    df = df.with_columns([
        (pl.col('regime') != pl.col('regime').shift(1)).over('pair').fill_null(True).cum_sum().alias('regime_group')
    ])
    
    # 6. Final Aggregations
    print("Performing final aggregations...")
    # Calculate returns for common horizon
    df = df.with_columns([
        ((pl.col('close').shift(-5).over('pair') - pl.col('close')) / pl.col('close') * 10000).alias('ret_5b')
    ])
    
    agg_exprs = [
        pl.len().alias('count'),
        pl.col('ret_5b').mean().alias('ret_5b_mean'),
        pl.col('ret_5b').quantile(0.01).alias('tail_risk_1pct'), # VaR
        pl.col('target_proxy').mean().alias('win_rate_proxy'),  # Hit rate
        pl.col('timestamp').dt.hour().mean().alias('avg_hour'), # Session alignment
    ]
    
    summary = df.group_by(['bucket_5bps', 'bucket_3bps']).agg(agg_exprs).sort(['bucket_5bps', 'bucket_3bps'])
    
    # Calculate avg persistence per bucket
    persistence = df.group_by(['regime_group', 'bucket_5bps', 'bucket_3bps']).agg([
        pl.len().alias('bars_in_state')
    ]).group_by(['bucket_5bps', 'bucket_3bps']).agg([
        pl.col('bars_in_state').mean().alias('avg_persistence')
    ])
    
    final_summary = summary.join(persistence, on=['bucket_5bps', 'bucket_3bps'])
    
    # Selection of top signals
    print("\n### Advanced Regime Statistics (avg_dur buckets)")
    print(final_summary.sort('win_rate_proxy', descending=True).head(10))
    
    final_summary.write_csv("models/duration_advanced_stats.csv")
    print("\nFull Advanced Stats saved to models/duration_advanced_stats.csv")

if __name__ == "__main__":
    run_advanced_eda()
