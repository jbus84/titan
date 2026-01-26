
import sys
import os
import pandas as pd
import numpy as np
import joblib

# Add src to path
sys.path.append(os.getcwd())

from src.core import titan_config as t_cfg
from src.strategy.ftmo_sim import precompute_trade_outcomes

def debug_mrm_exits():
    print("--- Debugging MRM Exits ---")
    
    pair = "USDJPY"
    
    # Use Config Path
    tick_dir = os.path.join(t_cfg.TICK_ROOT, pair)
    if not os.path.exists(tick_dir):
        print(f"No ticks for {pair} at {tick_dir}")
        return

    print(f"Scanning ticks in {tick_dir}...")
    import glob
    files = glob.glob(f"{tick_dir}/*.parquet")
    files.sort()
    
    # Filter for 2024 to be relevant
    files = [f for f in files if "2024" in f]
    
    if not files:
        print("No files for 2024.")
        return
        
    # Pick a file (Jan 2024)
    target_file = files[0]
    print(f"Using {target_file}")
    
    # Create Dummy Candidates that trigger every hour to test execution logic
    import polars as pl
    df = pl.read_parquet(target_file)
    
    # Sample every 1000th row as a "Signal"
    subset = df[::1000]
    
    candidates = []
    print(f"Simulating {len(subset)} signals...")
    
    for row in subset.iter_rows(named=True):
        ts = row['timestamp'] # or ts?
        if 'ts' in row: ts = row['ts']
        
        # Determine price
        price = row['price'] if 'price' in row else (row['ask']+row['bid'])/2
        
        c = {
            'time': pd.to_datetime(ts),
            'pair': pair,
            'yyyymm': pd.to_datetime(ts).strftime('%Y%m'),
            'type': 'BUY', # Test BUY
            'price': price,
            'tp': 5.0,
            'sl': 100.0,
            'entry_limit_bps': 0.0, # At Close/Mid
            'timeout_hours': 2.0,
            'valid': False # Will be set by sim
        }
        candidates.append(c)
        
    # Run Sim
    results = precompute_trade_outcomes(candidates)
    
    print(f"Executed Trades: {len(results)}")
    
    # Analyze Exits
    results_df = pd.DataFrame(results)
    if results_df.empty:
        print("No trades executed.")
        return
        
    print("\n--- Exit Breakdown ---")
    print(results_df['result'].value_counts())
    
    print("\n--- PnL Breakdown (BPS) ---")
    print(results_df.groupby('result')['gross_pnl_bps'].mean())
    
    # Analyze Spreads
    if 'entry_spread_bps' in results_df.columns:
        avg_spread = results_df['entry_spread_bps'].mean()
        max_spread = results_df['entry_spread_bps'].max()
        # JPY Pip = 0.01. Price ~145. 1 BPS = 0.0145. 
        # BPS to Pips = BPS * Price / 10000 / 0.01 ? 
        # Or simply: Spread in BPS * 10000 / 100 * Price? No.
        # Spread fraction = spread_bps/10000.
        # Spread Amt = Price * Fraction.
        # Pips = Amt / 0.01.
        # Approx: 1 BPS on JPY (145) = 1.45 Pips.
        
        avg_spread_pips = avg_spread * 1.45 # Approx
        
        print("\n--- Spread Analysis (Simulation) ---")
        print(f"Avg Spread: {avg_spread:.2f} bps (~{avg_spread_pips:.2f} pips)")
        print(f"Max Spread: {max_spread:.2f} bps")
    
    print("\n--- Sample BOSS LOSS ---")
    losses = results_df[results_df['result'] == 'LOSS']
    if not losses.empty:
        print(losses.head())
    else:
        print("No Stop Losses hit!")


if __name__ == "__main__":
    debug_mrm_exits()
