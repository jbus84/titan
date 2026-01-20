
import sys
import os
import polars as pl
import pandas as pd
import numpy as np

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../analysis')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../ftmo')))

from src.core import titan_config as t_cfg
from ftmo_sim import reconstruct_equity, precompute_trade_outcomes

def analyze_retrained_drift():
    print("=== Monthly Performance Drift Analysis (RETRAINED) ===")
    
    # 1. Load Retrained Signals
    signal_path = 'src/ftmo/signals_2025_retrained.parquet'
    if not os.path.exists(signal_path):
        print("Retrained signal file not found.")
        return

    df_signals = pl.read_parquet(signal_path)
    print(f"Loaded {len(df_signals)} retrained signals.")
    
    # 2. Prepare Candidates
    candidates = []
    print(f"Preparing Candidates...")
    for row in df_signals.iter_rows(named=True):
        if row['pair'] in t_cfg.EXCLUDED_PAIRS:
            continue
            
        side = row['side']
        # Use dynamic TP/SL if present in parquet, else config?
        # Simulation script saved TP/SL in parquet.
        tp = row.get('tp', t_cfg.BUY_TP_BPS if side == 'BUY' else t_cfg.SELL_TP_BPS)
        sl = row.get('sl', t_cfg.BUY_SL_BPS if side == 'BUY' else t_cfg.SELL_SL_BPS)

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
    # Calculate PnL curve
    
    monthly_stats = {}
    comm_bps = 0.5
    
    for t in candidates:
        if 'gross_pnl_bps' not in t:
             continue
        
        gross = t['gross_pnl_bps']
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
    x = np.arange(len(pnl_curve))
    y = np.array(pnl_curve)
    if len(x) > 1:
        slope, intercept = np.polyfit(x, y, 1)
        print("\n--- Decay Analysis ---")
        print(f"Monthly PnL Trend Slope: {slope:.2f} bps/month")
        
        if slope < -100:
            print("WARNING: Still drifting downwards.")
        elif slope > 0:
            print("SUCCESS: Positive or Stable Trend.")
        else:
            print("ACCEPTABLE: Slight negative but improved.")
    else:
        print("Not enough months for trend analysis.")

if __name__ == "__main__":
    analyze_retrained_drift()
