
import sys
import os
import polars as pl
import pandas as pd
import numpy as np

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../analysis')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../ftmo')))

import titan_config as t_cfg
import ftmo_config as ftmo_cfg

def investigate_spike():
    print("=== Investigating April 2025 Volume Spike ===")
    
    # 1. Load Signals
    signal_path = 'src/ftmo/signals_2025.parquet'
    if not os.path.exists(signal_path):
        print("Signal file not found.")
        return

    df = pl.read_parquet(signal_path)
    
    # Filter for April
    # Check Timestamp format
    # Polars dt support
    
    df = df.with_columns(pl.col('timestamp').dt.month().alias('month'))
    df_april = df.filter(pl.col('month') == 4)
    
    print(f"Total Signals in April: {len(df_april)}")
    
    # 2. Check for Duplicates (Pair + Timestamp)
    # If we have multiple signals for same pair at same time (e.g. Buy AND Sell, or duplicates)
    
    dupes = df_april.group_by(['pair', 'timestamp']).len().filter(pl.col('len') > 1)
    if len(dupes) > 0:
        print(f"CRITICAL: Found {len(dupes)} duplicate timestamps!")
        print(dupes.head())
    else:
        print("No duplicates found (Pair+Timestamp is unique).")
        
    # 3. Check Frequency per Pair
    counts = df_april['pair'].value_counts().sort('count', descending=True)
    print("\nTrades per Pair (April):")
    print(counts)
    
    # 4. Check Intervals
    # Are we trading every minute?
    # Pick top pair
    top_pair = counts['pair'][0]
    df_pair = df_april.filter(pl.col('pair') == top_pair).sort('timestamp')
    
    timestamps = df_pair['timestamp'].to_numpy()
    diffs = np.diff(timestamps).astype('timedelta64[m]').astype(int)
    
    print(f"\nTime Interval Analysis for {top_pair}:")
    print(f"Min Interval: {diffs.min()} mins")
    print(f"Avg Interval: {diffs.mean():.1f} mins")
    print(f"Count < 5 mins: {len(diffs[diffs < 5])}")
    
    if diffs.min() == 1:
        print("WARNING: Trading every minute! Signal is persistent.")
        # This implies we are opening new positions every minute while previous one is open?
        # FTMO Simulator logic: `if current_lots > max_open_lots`.
        # If max_lots is loose, we might stack trades.
        # But `reconstruct_equity` might not check `max_open_lots` properly if configured wrong?
        # Wait, `reconstruct_equity` in `ftmo_sim.py` DOES check `max_open_lots`.
        # Line 469: `if current_lots > max_open_lots: max_open_lots = current_lots`
        # It TRACKS exposure, it doesn't BLOCK Entry?
        # Let's check `ftmo_sim.py` around line 276 (Entry logic).
        # Actually `ftmo_sim.py` logic:
        # `for ev in events:`
        # `if ev['type'] == 'ENTRY':`
        #   `# Check Margin / Max Lots`
        #   `current_lots = sum(...)`
        #   `if current_lots + trade_size > cfg.MAX_OPEN_LOTS_PER_SYMBOL: continue`?
        
    print("\nChecking FTMO Simulator Logic in code review...")

if __name__ == "__main__":
    investigate_spike()
