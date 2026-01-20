
import sys
import os
import polars as pl
import pandas as pd
import numpy as np

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src/analysis')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src/ftmo')))

from src.core import titan_config as cfg
from src.core import ftmo_config as ftmo_cfg
from ftmo_sim import precompute_trade_outcomes

def analyze_bias():
    print("=== Buy/Sell Bias Analysis (2025) ===")
    
    # 1. Load Signals (Standard Model)
    # We use the standard signals_2025.parquet if available, or generate/load from somewhere.
    # The drift analysis used 'src/ftmo/signals_2025_retrained.parquet'.
    # Let's use the standard one 'src/ftmo/signals_2025.parquet' if existing?
    # Or fallback to retrained.
    
    path = 'src/ftmo/signals_2025.parquet'
    if not os.path.exists(path):
        path = 'src/ftmo/signals_2025_retrained.parquet'
        
    if not os.path.exists(path):
        print("No signal file found.")
        return

    print(f"Loading {path}...")
    df = pl.read_parquet(path)
    
    # 2. Prepare Candidates
    candidates = []
    print("Preparing Candidates...")
    for row in df.iter_rows(named=True):
        if row['pair'] in cfg.EXCLUDED_PAIRS: continue
        
        # Determine TP/SL based on Side
        # Assuming config static values for now as 'tp' col might not exist or be dynamic
        side = row['side']
        if side == 'BUY':
            tp = cfg.BUY_TP_BPS
            sl = cfg.BUY_SL_BPS
        else:
            tp = cfg.SELL_TP_BPS # -10 means drop of 10bps
            sl = cfg.SELL_SL_BPS

        candidates.append({
            'time': row['timestamp'],
            'pair': row['pair'],
            'type': side,
            'price': row['close'],
            'tp': abs(tp), # FTMO Sim expects positive magnitude usually? 
                           # check ftmo_sim logic.
                           # ftmo_sim: 
                           # if type == 'BUY': exit_tp = price * (1 + tp/10000)
                           # if type == 'SELL': exit_tp = price * (1 - tp/10000)
                           # So if SELL_TP_BPS is -10, we want to pass 10.
                           # Let's take absolute.
            'sl': sl, 
            'yyyymm': row['timestamp'].strftime('%Y%m')
        })
        
    print(f"Running Simulation on {len(candidates)} trades...")
    results = precompute_trade_outcomes(candidates)
    
    # 3. Aggregation
    print("\n--- Buy vs Sell PnL Breakdown ---")
    print(f"{'Month':<10} | {'Buy PnL':<10} | {'Sell PnL':<10} | {'Total PnL':<10} | {'Bias':<10}")
    print("-" * 65)
    
    monthly_buy = {}
    monthly_sell = {}
    
    for r in results:
        if 'gross_pnl_bps' not in r: continue
        
        m = r['time'].strftime('%Y-%m')
        pnl = r['gross_pnl_bps'] - 0.5 - r.get('exit_spread_bps', 0.0)
        
        if r['type'] == 'BUY':
            monthly_buy[m] = monthly_buy.get(m, 0) + pnl
        else:
            monthly_sell[m] = monthly_sell.get(m, 0) + pnl
            
    months = sorted(set(list(monthly_buy.keys()) + list(monthly_sell.keys())))
    
    for m in months:
        b = monthly_buy.get(m, 0)
        s = monthly_sell.get(m, 0)
        t = b + s
        
        # Bias metric: Buy / (Buy+Sell abs)
        # Or simple description
        if b > 0 and s > 0: bias = "Balanced"
        elif b > 0 and s < 0: bias = "Long Only"
        elif b < 0 and s > 0: bias = "Short Only"
        else: bias = "Both Loss"
        
        print(f"{m:<10} | {b:<10.0f} | {s:<10.0f} | {t:<10.0f} | {bias:<10}")

if __name__ == "__main__":
    # Override TICK_ROOT if needed
    cfg.TICK_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../data'))
    analyze_bias()
