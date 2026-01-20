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
from ftmo_sim import precompute_trade_outcomes

def run_sell_analysis():
    print(f"=== Sell-Side Optimization Analysis ===")
    
    # Load Data
    signal_path = os.path.join(os.path.dirname(__file__), 'signals_2025.parquet')
    df_signals = pl.read_parquet(signal_path)
    
    # Config Params to Test
    SL_LEVELS = [30, 40, 50, 60]
    TP_LEVELS = [-10, -15, -20] # Note: Sell TP is negative (price drop)
    
    # 1. Filter for SELLS only
    # Note: We do NOT apply exclusions yet, we want to find toxic pairs.
    sell_rows = df_signals.filter(pl.col('side') == 'SELL')
    
    if len(sell_rows) == 0:
        print("No Sell Signals Found!")
        return

    print(f"Total Sell Signals: {len(sell_rows)}")

    # 2. Iterate Configs
    full_results = []
    
    # 2. Iterate Configs (Skipping Sweep, using known best)
    # Best Config from previous run: TP=-10, SL=60
    best_tp = -10
    best_sl = 60
    
    print(f"\n=== Pair Analysis for Best Sell Config (TP={best_tp}, SL={best_sl}) ===")
    
    candidates = []
    for row in sell_rows.iter_rows(named=True):
        candidates.append({
            'time': row['timestamp'],
            'pair': row['pair'],
            'type': 'SELL',
            'price': row['close'],
            'tp': best_tp,
            'sl': best_sl,
            'prob': row['prob'],
            'yyyymm': row['timestamp'].strftime('%Y%m')
        })
    processed = precompute_trade_outcomes(candidates)
    
    # Calculate Net PnL Manually
    COMM_BPS = 0.6
    pair_stats = {}
    
    for c in processed:
        # Net Calc
        gross = c['gross_pnl_bps']
        cost = COMM_BPS
        if c['result'] in ['LOSS', 'TIMEOUT']:
            cost += c['exit_spread_bps']
        net = gross - cost
        
        p = c['pair']
        if p not in pair_stats: pair_stats[p] = {'net': 0, 'count': 0}
        pair_stats[p]['net'] += net
        pair_stats[p]['count'] += 1
        
    pair_res = []
    for p, s in pair_stats.items():
        ev = s['net'] / s['count'] if s['count'] > 0 else 0
        pair_res.append({'Pair': p, 'EV': ev, 'Count': s['count'], 'Net': s['net']})
        
    df_pairs = pd.DataFrame(pair_res).sort_values('EV', ascending=False)
    print(df_pairs.to_string(index=False))

if __name__ == "__main__":
    run_sell_analysis()
