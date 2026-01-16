"""
Multi-Pair Limit Order Edge Analysis (Polars Optimized)
=======================================================
Replicating the limit order edge analysis using fast Polars operations.

Configuration:
- Bar Size: 15 minutes
- Direction: Test both Buy (Fade Drop) and Sell (Fade Rally)
- Sessions: Asian, London, NY
"""

import polars as pl
import numpy as np
from scipy import stats
import glob
import os
import warnings
warnings.filterwarnings('ignore')

def load_and_process_pair(pair, path_pattern, limits, cost_bps):
    print(f"\n" + "="*80)
    print(f"ANALYSIS: {pair} (Cost = {cost_bps} bps)")
    print("="*80)
    
    files = sorted(glob.glob(path_pattern))
    if not files:
        print(f"No files found for {pair}")
        return

    # Load all files lazily or eagerly depending on memory
    try:
        # Eager load is usually fine for <10GB on modern machines, but let's be safe with scan_parquet if needed
        # We will use read_parquet for simplicity if it fits in RAM, otherwise scan
        # Given 215M ticks might be large, let's process file by file and aggregate bars?
        # Actually, let's try reading all columns needed ('timestamp', 'bid', 'ask') efficiently.
        
        q = pl.scan_parquet(files)
        
        # Standardize column names
        schema_cols = q.collect_schema().names()
        if 'ts' in schema_cols:
            q = q.rename({'ts': 'timestamp'})
        
        # specific handling for 'mid'
        if 'mid' not in schema_cols:
            if 'bid' in schema_cols and 'ask' in schema_cols:
                q = q.with_columns(((pl.col('bid') + pl.col('ask')) / 2).alias('mid'))
            elif 'close' in schema.names:
                q = q.with_columns(pl.col('close').alias('mid'))
                
        # Resample to 15min bars
        # Polars: truncate timestamp, group_by, take last
        bars = (
            q.sort('timestamp')
             .group_by_dynamic('timestamp', every='15m')
             .agg(pl.col('mid').last().alias('price'))
             .collect()  # Collect bars (much smaller than ticks)
        )
        
        # Calculate returns and next returns
        bars = bars.sort('timestamp').with_columns([
            (pl.col('price').pct_change() * 10000).alias('ret'),
            (pl.col('timestamp').dt.hour()).alias('hour')
        ])
        
        bars = bars.with_columns([
            pl.col('ret').shift(-1).alias('next_ret')
        ]).drop_nulls()
        
        # Define Sessions
        # London: 07-16 UTC
        bars = bars.with_columns(
            pl.when(pl.col('hour').is_between(7, 15)).then(pl.lit('London'))
              .when(pl.col('hour').is_between(12, 20)).then(pl.lit('NY'))
              .otherwise(pl.lit('Asian'))
              .alias('session')
        )
        
        print(f"{'Limit':>6} | {'Dir':>4} | {'Fills':>6} | {'Gross':>7} | {'Net':>7} | {'Win%':>5} | {'p-val':>6} | {'London Net':>10}")
        print("-" * 80)
        
        for dist in limits:
            # 1. Buy Limit (Fade Drop)
            buy_fills = bars.filter(pl.col('ret') < -dist)
            
            if len(buy_fills) > 20:
                gross = buy_fills['next_ret'].mean()
                net = gross - cost_bps
                win = (buy_fills['next_ret'] > 0).mean() * 100
                
                rets = buy_fills['next_ret'].to_numpy()
                _, p = stats.ttest_1samp(rets, 0)
                sig = '*' if p < 0.05 else ''
                
                lon_fills = buy_fills.filter(pl.col('session') == 'London')
                lon_net = (lon_fills['next_ret'].mean() - cost_bps) if len(lon_fills) > 10 else -99.9
                lon_net_str = f"{lon_net:10.3f}" if lon_net != -99.9 else "       n/a"

                print(f"{dist:>6} | {'BUY':>4} | {len(buy_fills):>6} | {gross:>7.3f} | {net:>7.3f} | {win:>5.1f} | {p:.4f}{sig} | {lon_net_str}")
                
                # Hourly Breakdown Check (Verbose if profitable or interesting)
                if net > -0.2 or len(buy_fills) > 1000:
                   hourly = buy_fills.group_by('hour').agg(
                       pl.count('next_ret').alias('n'),
                       pl.mean('next_ret').alias('avg_ret')
                   ).sort('hour')
                   
                   # Print hourly if any hour is super profitable (> 2 bps)
                   profitable_hours = hourly.filter((pl.col('avg_ret') - cost_bps) > 1.0)
                   if len(profitable_hours) > 0:
                       print(f"      >>> Best Hours (Net > 1.0 bps):")
                       for row in profitable_hours.iter_rows(named=True):
                           print(f"          Hour {row['hour']:02d}: N={row['n']}, Net={row['avg_ret']-cost_bps:.2f} bps")

            # 2. Sell Limit (Fade Rally)
            sell_fills = bars.filter(pl.col('ret') > dist)

            
            if len(sell_fills) > 20:
                gross = -sell_fills['next_ret'].mean()
                net = gross - cost_bps
                win = (sell_fills['next_ret'] < 0).mean() * 100
                
                rets = -sell_fills['next_ret'].to_numpy()
                _, p = stats.ttest_1samp(rets, 0)
                sig = '*' if p < 0.05 else ''
                
                lon_fills = sell_fills.filter(pl.col('session') == 'London')
                lon_net = (-lon_fills['next_ret'].mean() - cost_bps) if len(lon_fills) > 10 else -99.9
                lon_net_str = f"{lon_net:10.3f}" if lon_net != -99.9 else "       n/a"

                print(f"{dist:>6} | {'SELL':>4} | {len(sell_fills):>6} | {gross:>7.3f} | {net:>7.3f} | {win:>5.1f} | {p:.4f}{sig} | {lon_net_str}")
                
    except Exception as e:
        print(f"Error processing {pair}: {e}")
        import traceback
        traceback.print_exc()

def main():
    # 1. USDJPY (0.5 bps)
    load_and_process_pair(
        'USDJPY', 
        'data/usdjpy/USDJPY_*_ticks.parquet', 
        range(3, 20, 2), 
        0.5
    )
    
    # 2. XAUUSD (1.0 bps)
    load_and_process_pair(
        'XAUUSD', 
        'data/xauusd/tick/XAUUSD_*_ticks.parquet', 
        [5, 10, 15, 20, 25, 30, 40, 50], 
        1.0
    )
    
    # 3. GBPUSD (0.5 bps)
    load_and_process_pair(
        'GBPUSD', 
        '/Users/danielfisher/repositories/forex-directional-forecasting/data/tick/GBPUSD/GBPUSD_*_ticks.parquet', 
        range(3, 25, 2), 
        0.5
    )

if __name__ == "__main__":
    main()
