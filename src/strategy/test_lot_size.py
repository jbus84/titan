import polars as pl
import numpy as np
import pandas as pd
import os
import sys
from datetime import datetime, timezone
from src.core import ftmo_config as cfg
# Add analysis path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../analysis')))
from src.core import titan_config as t_cfg
from ftmo_sim import precompute_trade_outcomes, reconstruct_equity

def run_monthly_ev_test(lot_sizes):
    print(f"=== Monthly EV Validation (Infinite Time Analysis) ===")
    
    # Load Data
    signal_path = os.path.join(os.path.dirname(__file__), 'signals_2025.parquet')
    df_signals = pl.read_parquet(signal_path)
    
    # Baseline simulation params
    FIXED_TP = t_cfg.BUY_TP_BPS
    FIXED_SL = t_cfg.BUY_SL_BPS
    
    # Exclusion List (Single Source of Truth)
    EXCLUDED_PAIRS = t_cfg.EXCLUDED_PAIRS
    print(f"Excluded Pairs: {EXCLUDED_PAIRS}")
    
    # 1. Prepare Candidates (Filtered)
    current_candidates = []
    for row in df_signals.iter_rows(named=True):
        if row['pair'] in EXCLUDED_PAIRS:
            continue
        
        side = row['side']
        if side == 'BUY':
            tp = t_cfg.BUY_TP_BPS
            sl = t_cfg.BUY_SL_BPS
        else:
            tp = t_cfg.SELL_TP_BPS
            sl = t_cfg.SELL_SL_BPS
            
        current_candidates.append({
            'time': row['timestamp'],
            'pair': row['pair'],
            'type': side,
            'price': row['close'],
            'tp': tp,
            'sl': sl,
            'prob': row['prob'],
            'yyyymm': row['timestamp'].strftime('%Y%m'),
            'month': row['timestamp'].month
        })
        
    print(f"Total Candidates after exclusion: {len(current_candidates)}")
    current_candidates = precompute_trade_outcomes(current_candidates)
    
    # Sweep 0.01 to 0.10
    test_lots = [round(x, 2) for x in np.arange(0.01, 0.11, 0.01)]
    
    results = []
    
    for lot_size in test_lots:
        print(f"\nTesting {lot_size} Lots...", end='', flush=True)
        
        counts = {'pass': 0, 'hard_fail': 0, 'timeout': 0}
        total_months = 12
        avg_days_list = []
        
        for m in range(1, 13):
            # Filter for this month start
            start_date = datetime(2025, m, 1, tzinfo=timezone.utc)
            # Use all data from start_date onwards (Assume Infinite Time, or at least full remaining year)
            subset = [c for c in current_candidates if c['time'] >= start_date]
            
            if not subset:
                continue
                
            r = reconstruct_equity(subset, perturbed=True, lot_size=lot_size)
            
            target_dt = r.get('first_target_hit_dt')
            fail_dt = r.get('first_fail_dt')
            
            # Logic:
            # If fail_dt exists -> Hard Fail (unless target hit before)
            # If target_dt exists -> Pass (if no fail before)
            # Else -> Timeout
            
            if r['failed'] and (target_dt is None or fail_dt < target_dt):
                counts['hard_fail'] += 1
            elif target_dt is not None:
                counts['pass'] += 1
                days = (target_dt - subset[0]['time']).days
                avg_days_list.append(max(1, days))
            else:
                counts['timeout'] += 1
                
        pass_rate_strict = counts['pass'] / total_months
        survival_rate = (counts['pass'] + counts['timeout']) / total_months
        hard_fail_rate = counts['hard_fail'] / total_months
        avg_days = np.mean(avg_days_list) if avg_days_list else 0.0
        
        results.append({
            'Lots': lot_size,
            'PassRate_Strict': pass_rate_strict * 100,
            'Survival_Rate': survival_rate * 100,
            'Hard_Fail_Rate': hard_fail_rate * 100,
            'AvgDays': avg_days
        })

    print("\n\n=== Final Validation Results (Infinite Time Horizon) ===")
    print(f"{'Lots':<6} | {'Strict Pass':<12} | {'Survival (True Pass)':<20} | {'Hard Fail':<10} | {'Avg Days':<10}")
    print("-" * 75)
    for res in results:
        print(f"{res['Lots']:<6} | {res['PassRate_Strict']:>5.1f}%       | {res['Survival_Rate']:>5.1f}%                | {res['Hard_Fail_Rate']:>5.1f}%     | {res['AvgDays']:<10.1f}") 

if __name__ == "__main__":
    run_monthly_ev_test([])
