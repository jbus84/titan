import pandas as pd
import numpy as np
import sys
import os
import matplotlib.pyplot as plt

sys.path.append(os.getcwd())
from src.analysis.backtest_dtw_limit import run_backtest

def analyze_slippage():
    print('=== Execution Cost & Slippage Analysis ===')
    
    # We'll use Gold as the benchmark
    name = "Gold"
    aligned_path = "data/aligned_futures_spot.parquet"
    scan_path = "data/dtw_regime_scan.csv"
    
    # Cost scenarios (Round Trip in Basis Points)
    # 0.5 = Institutional Limit (Rebate?)
    # 1.0 = Retail Limit (Comm only)
    # 1.5 = "Sloppy" Limit
    # 2.0 = Good Market Order (Spread + Comm)
    # 3.0 = Typical Retail Market Order
    COST_LEVELS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    
    # Run Baseline ONCE to get Gross PnL (Cost = 0)
    # Note: run_backtest applies cost internally. We need to strip it out or modify run_backtest.
    # Actually, run_backtest applies COST_BPS line-by-line.
    # To be efficient, we can run it with Cost=0, then apply costs in post-processing.
    
    # Wait, run_backtest hardcodes COST_BPS = 1.0.
    # We'll need to calculate Gross PnL from the returned DataFrame.
    # PnL = (Exit/Entry - 1) * 10000 * Direction
    # To get Gross, we simply add back 1.0 bps to the returned 'pnl_bps'.
    
    trades = run_backtest(aligned_path, scan_path, name)
    
    if trades.empty:
        print("No trades generated.")
        return
        
    trades['gross_pnl'] = trades['pnl_bps'] + 1.0 # Recover Gross PnL
    
    summary = []
    
    for cost in COST_LEVELS:
        # Calculate Net PnL for this cost level
        net_pnls = trades['gross_pnl'] - cost
        
        summary.append({
            'Cost (bps)': cost,
            'Execution Type': 'Limit' if cost <= 1.5 else 'Market',
            'Net PnL': net_pnls.sum(),
            'Avg Net PnL': net_pnls.mean(),
            'Win Rate': (net_pnls > 0).mean(),
            'Sharpe': net_pnls.mean() / net_pnls.std() * np.sqrt(252 * 24),
            'Viable?': 'YES' if net_pnls.sum() > 0 else 'NO'
        })
        
    df_results = pd.DataFrame(summary)
    print(f"\n--- Slippage Impact Report ({name}) ---")
    print(df_results.to_string(index=False))
    
    # Find Break-Even
    avg_gross = trades['gross_pnl'].mean()
    print(f"\nAverage Gross Profit per Trade: {avg_gross:.2f} bps")
    print(f"Break-Even Cost: {avg_gross:.2f} bps")
    
    if avg_gross < 2.0:
        print("\nVERDICT: Market Orders (Cost ~2.0 bps) are NOT VIABLE.")
        print("RECOMMENDATION: Passive Limit Orders Only.")
    else:
        print("\nVERDICT: Market Orders MIGHT be viable (Margin exists).")

if __name__ == '__main__':
    analyze_slippage()
