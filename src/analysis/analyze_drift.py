
import sys
import os
import polars as pl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../analysis')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../ftmo')))

from src.core import titan_config as t_cfg
from ftmo_sim import reconstruct_equity, precompute_trade_outcomes

def analyze_monthly_drift():
    print("=== Titan Monthly Performance Drift Analysis (2025) ===")
    
    # 1. Load Signals
    signal_path = 'src/ftmo/signals_2025.parquet'
    if not os.path.exists(signal_path):
        print("Signal file not found.")
        return

    df_signals = pl.read_parquet(signal_path)
    
    # 2. Prepare Candidates
    candidates = []
    print(f"Preparing Candidates (Excluding: {t_cfg.EXCLUDED_PAIRS})...")
    for row in df_signals.iter_rows(named=True):
        if row['pair'] in t_cfg.EXCLUDED_PAIRS:
            continue
            
        side = row['side']
        if side == 'BUY':
            tp = t_cfg.BUY_TP_BPS
            sl = t_cfg.BUY_SL_BPS
        else:
            tp = t_cfg.SELL_TP_BPS
            sl = t_cfg.SELL_SL_BPS

        candidates.append({
            'time': row['timestamp'],
            'pair': row['pair'],
            'type': side,
            'price': row['close'],
            'tp': tp,
            'sl': sl,
            'yyyymm': row['timestamp'].strftime('%Y%m')
        })
        
    candidates = precompute_trade_outcomes(candidates)
    
    # Run Simulation
    r = reconstruct_equity(candidates, perturbed=False, lot_size=t_cfg.LOT_SIZE)
    
    # We need trade-by-trade results to group by Month
    # reconstruct_equity returns 'final_balance' etc. but internal trades are not exposed?
    # Ah, we need to modify ftmo_sim.py to return trades? 
    # Or implement grouping here.
    # Wait, `reconstruct_equity` calculates balance step-by-step but doesn't return the list.
    
    # Let's write a simple aggregation loop here since we have 'candidates' with outcomes.
    # Outcome is in candidate['result']? No, precompute doesn't set PnL.
    # Recostruct sets PnL.
    
    # Alternative: Use `ftmo_sim.py` logic.
    # Actually, we can assume 'result' is 'WIN' or 'LOSS' based on precompute?
    # No, precompute sets `sim_exit_price` and `result`.
    
    # Let's extract PnL.
    monthly_stats = {}
    
    comm_bps = 0.5
    
    for t in candidates:
        if 'gross_pnl_bps' not in t:
             continue
             
        gross = t['gross_pnl_bps']
        
        # Logic from ftmo_sim.py:
        # Cost = comm + exit_spread (for market orders)
        # Note: WIN (Limit Exit) has exit_spread=0.
        
        exit_spread = t.get('exit_spread_bps', 0.0)
        cost = comm_bps + exit_spread
        
        net = gross - cost
        
        month = t['time'].strftime('%Y-%m')
        if month not in monthly_stats:
            monthly_stats[month] = []
        monthly_stats[month].append(net)
        
    # Report
    print(f"{'Month':<10} | {'Trades':<8} | {'Win Rate':<10} | {'Avg BPS':<10} | {'Total BPS':<10}")
    print("-" * 60)
    
    total_bps = 0
    months = sorted(monthly_stats.keys())
    
    pnl_curve = []
    
    for m in months:
        pnls = monthly_stats[m]
        count = len(pnls)
        wins = len([p for p in pnls if p > 0])
        wr = wins / count * 100
        avg = np.mean(pnls)
        tot = np.sum(pnls)
        total_bps += tot
        pnl_curve.append(tot)
        
        print(f"{m:<10} | {count:<8} | {wr:<9.1f}% | {avg:<9.2f}  | {tot:<10.0f}")
        
    # Check for decay
    # Simple linear fit on monthly PnL
    x = np.arange(len(pnl_curve))
    y = np.array(pnl_curve)
    slope, intercept = np.polyfit(x, y, 1)
    
    print("\n--- Decay Analysis ---")
    print(f"Monthly PnL Trend Slope: {slope:.2f} bps/month")
    
    if slope < -500:
        print("ALERT: Significant performance decay detected!")
    elif slope < 0:
        print("WARNING: Slight performance decay.")
    else:
        print("PASS: Performance is stable or increasing.")

if __name__ == "__main__":
    analyze_monthly_drift()
