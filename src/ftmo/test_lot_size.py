import polars as pl
import numpy as np
import pandas as pd
import os
import sys
from datetime import datetime, timezone
import ftmo_config as cfg
from ftmo_sim import precompute_trade_outcomes, reconstruct_equity

def run_monthly_ev_test(lot_sizes):
    print(f"=== Monthly EV Analysis (Removal of Start-Date Bias) ===")
    
    # Load Data
    signal_path = os.path.join(os.path.dirname(__file__), 'signals_2025.parquet')
    df_signals = pl.read_parquet(signal_path)
    
    all_candidates = []
    for row in df_signals.iter_rows(named=True):
        all_candidates.append({
            'time': row['timestamp'],
            'pair': row['pair'],
            'type': row['side'],
            'price': row['close'],
            'tp': row.get('tp_bps', 10.0),
            'sl': row.get('sl_bps', 10.0),
            'yyyymm': row['timestamp'].strftime('%Y%m'),
            'month': row['timestamp'].month
        })
        
    all_candidates = precompute_trade_outcomes(all_candidates)
    
    results = []
    
    for lot_size in lot_sizes:
        print(f"\nTesting {lot_size} Lots...", end='', flush=True)
        
        monthly_passes = 0
        total_months = 12
        avg_days_list = []
        
        for m in range(1, 13):
            # Filter for this month start
            # actually we simulate starting at month M, running until... target hit or fail.
            # Ideally we allow running into next months.
            # So Filter candidates where time >= Month M Start.
            # And reset balance at start of M.
            
            # Find start index
            # This is slightly complex with list. Let's just filter by time >= 2025-M-01
            start_date = datetime(2025, m, 1, tzinfo=timezone.utc)
            subset = [c for c in all_candidates if c['time'] >= start_date]
            
            if not subset:
                continue
                
            # Run Single Iteration (Deterministic is fine for speed, or small perturbation?)
            # Let's run 1 perturbed run per month roughly represents "Average Case".
            r = reconstruct_equity(subset, perturbed=True, lot_size=lot_size)
            
            target_dt = r.get('first_target_hit_dt')
            fail_dt = r.get('first_fail_dt')
            
            passed = False
            if target_dt is not None:
                if fail_dt is None or target_dt < fail_dt:
                    passed = True
                    monthly_passes += 1
                    days = (target_dt - subset[0]['time']).days
                    avg_days_list.append(max(1, days))
            
            print(f"{'P' if passed else 'F'}", end='', flush=True)
            
        pass_prob = monthly_passes / total_months
        avg_days = np.mean(avg_days_list) if avg_days_list else 0.0
        
        # Extrapolate Annual Passes
        # If Pass Prob is 50%, and avg time is 0.5 months.
        # How many passes per year?
        # Simulation:
        # Expected Value = Sum of (Pass Prob for Month i).
        # Simply: We just summed `monthly_passes`.
        # No, that assumes we overlap challenges.
        # If we run sequential:
        # Time per challenge = (Pass Time * Pass Rate) + (Fail Time * Fail Rate).
        # Passes per Year = 365 / Time per challenge * Pass Rate.
        # But simpler: Just report Monthly Pass Rate.
        
        results.append({
            'Lots': lot_size,
            'PassRate': pass_prob * 100,
            'AvgDays': avg_days,
            'TotalPasses': monthly_passes,
            'RiskNote': "High" if lot_size > 0.05 else "Med"
        })

    print("\n\n=== Monthly Seasonality Results ===")
    print(f"{'Lots':<6} | {'Pass Rate':<10} | {'Avg Days':<10} | {'Passes/Year (Est)':<20}")
    print("-" * 65)
    for res in results:
        # Est Passes / Year = Pass Rate * (12 months? No, sequential).
        # If avg days is 20 days.
        # Capacity = 365/20 = 18 slots.
        # Passes = 18 * PassRate.
        slots = 365 / (res['AvgDays'] if res['AvgDays'] > 0 else 30)
        est = (res['PassRate']/100.0) * slots
        print(f"{res['Lots']:<6} | {res['PassRate']:>6.1f}%    | {res['AvgDays']:<10.1f} | {est:<20.2f}")

if __name__ == "__main__":
    run_monthly_ev_test([0.05, 0.06])
