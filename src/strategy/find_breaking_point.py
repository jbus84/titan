import polars as pl
import numpy as np
import pandas as pd
import os
import sys

# Add src imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../analysis')))

from src.core import ftmo_config as cfg
from ftmo_sim import precompute_trade_outcomes, reconstruct_equity

def find_breaking_point():
    print("=== Titan Strategy Stress Test: Finding Max Viable Lot Size ===")
    
    # 1. Load Data Once
    signal_path = os.path.join(os.path.dirname(__file__), 'signals_2025.parquet')
    df_signals = pl.read_parquet(signal_path)
    
    candidates = []
    print("Preparing Candidates...")
    for row in df_signals.iter_rows(named=True):
        candidates.append({
            'time': row['timestamp'],
            'pair': row['pair'],
            'type': row['side'],
            'price': row['close'],
            'tp': row.get('tp_bps', 10.0),
            'sl': row.get('sl_bps', 10.0),
            'yyyymm': row['timestamp'].strftime('%Y%m')
        })
        
    # Heavy Lifting: Scan ticks once
    candidates = precompute_trade_outcomes(candidates)
    print(f"Loaded {len(candidates)} trade outcomes for simulation.")
    
    # 2. Iterate Lot Sizes
    current_lots = 0.05
    step = 0.01
    max_lots = 0.50 # Upper bound
    
    max_safe_lots = 0.05
    failure_lots = None
    fail_reason = None
    
    results_log = []
    
    while current_lots <= max_lots:
        print(f"\nTesting Lot Size: {current_lots:.2f}...")
        
        # Monte Carlo Mini (N=5 for speed, need 100% pass)
        iterations = 5
        passed_runs = 0
        worst_daily_loss = 0.0
        worst_total_loss = 0.0
        
        for i in range(iterations):
            # Perturbed run
            r = reconstruct_equity(candidates, perturbed=True, lot_size=current_lots)
            
            if r['max_daily_loss'] > worst_daily_loss: worst_daily_loss = r['max_daily_loss']
            if r['max_total_loss'] > worst_total_loss: worst_total_loss = r['max_total_loss']
            
            if not r['failed']:
                passed_runs += 1
        
        pass_rate = passed_runs / iterations
        print(f"  Pass Rate: {passed_runs}/{iterations}")
        print(f"  Worst Daily Loss: ${worst_daily_loss:.2f} (Limit $500)")
        
        results_log.append({
            'lots': current_lots,
            'pass_rate': pass_rate,
            'worst_daily': worst_daily_loss,
            'worst_total': worst_total_loss
        })
        
        if pass_rate < 1.0: # Strict requirement: Must pass all perturbations
            print(f"❌ FAILED at {current_lots:.2f} lots.")
            failure_lots = current_lots
            fail_reason = "Daily Loss" if worst_daily_loss > 500 else "Total Loss" # Likely Daily
            break
            
        max_safe_lots = current_lots
        current_lots += step
        
    # 3. Report
    print("\n=== Stress Test Results ===")
    print(f"Current Config: 0.05 Lots")
    print(f"Max Viable Config: {max_safe_lots:.2f} Lots")
    
    buffer_pct = ((max_safe_lots - 0.05) / 0.05) * 100
    print(f"Breathing Room: +{buffer_pct:.0f}% increase possible.")
    
    print("\nSample Progression:")
    for r in results_log:
        status = "✅" if r['pass_rate'] == 1.0 else "❌"
        print(f"  {r['lots']:.2f} Lots: {status} (Max Daily: ${r['worst_daily']:.0f})")

if __name__ == "__main__":
    find_breaking_point()
