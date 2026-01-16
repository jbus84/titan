import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.getcwd())
from src.analysis.backtest_dtw_limit import run_backtest

def analyze_timeouts():
    print('=== Timeout Exit Analysis ===')
    
    # We'll focus on Gold as the primary asset
    name = "Gold"
    data_path = "data/aligned_futures_spot.parquet"
    scan_path = "data/dtw_regime_scan.csv"
    
    # Run Backtest
    trades = run_backtest(data_path, scan_path, name)
    
    if trades.empty:
        print("No trades found.")
        return

    # Filter for Timeouts
    timeouts = trades[trades['exit_reason'] == 'timeout'].copy()
    reversions = trades[trades['exit_reason'] == 'reversion'].copy()
    
    print(f"\n--- Statistics for {name} ---")
    print(f"Total Trades: {len(trades)}")
    print(f"Timeouts: {len(timeouts)} ({len(timeouts)/len(trades):.1%})")
    print(f"Reversions: {len(reversions)} ({len(reversions)/len(trades):.1%})")
    
    print(f"\nAvg PnL (Reversion): {reversions['pnl_bps'].mean():.2f} bps")
    print(f"Avg PnL (Timeout):   {timeouts['pnl_bps'].mean():.2f} bps")
    
    # NOTE: The current backtest doesn't save the 'End Lag'. 
    # We assume 'Timeout' means it simply held for MAX_HOLD (30m).
    # To prove 'Partial Reversion', we need to look at the start/end prices.
    
    # Proxy for Reversion: absolute price change in the trade direction
    # If we went LONG and price went UP, we captured a move. 
    # Whether the 'lag' metric converged is secondary to PnL.
    
    timeouts['gross_pnl'] = timeouts['pnl_bps'] + 1.0 # Add back cost approx
    profitable_timeouts = timeouts[timeouts['gross_pnl'] > 0]
    
    print(f"\n--- Timeout Deep Dive ---")
    print(f"Profitable Timeouts: {len(profitable_timeouts)} ({len(profitable_timeouts)/len(timeouts):.1%})")
    print(f"Avg Gross PnL (Profitable Timeouts): {profitable_timeouts['gross_pnl'].mean():.2f} bps")
    
    print("\n--- Hypothesis ---")
    print("The 'Reversion' threshold (Lag < 1m) is too strict.")
    print("Example: Lag goes 10m -> 2m. This is a huge price move, but technically a 'Timeout'.")
    print("The strategy is effectively a '30-minute Mean Reversion' strategy with a Time Stop.")

if __name__ == '__main__':
    analyze_timeouts()
