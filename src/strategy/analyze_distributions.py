import polars as pl
import numpy as np
import pandas as pd
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../analysis')))

from src.core import ftmo_config as cfg
from ftmo_sim import precompute_trade_outcomes, reconstruct_equity

def analyze_distributions():
    print("=== Titan FTMO Distribution Analysis (Lot Size 0.04) ===")
    
    # 1. Load Signals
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
        
    # Precompute (Includes new currency logic implicitly? No, currency logic is in reconstruct_equity)
    cands_processed = precompute_trade_outcomes(candidates)
    
    # 2. Run Sim (Unperturbed)
    # This will use the UPDATED reconstruct_equity with proper currency conversion
    result = reconstruct_equity(cands_processed, perturbed=False, lot_size=0.04)
    
    # 3. Analyze Trades from reconstructing logic?
    # reconstruct_equity returns aggregate stats. We need trade-by-trade breakdown.
    # We'll re-implement a lightweight collector here or just trust the summary logic inside reconstruct?
    # Actually, `reconstruct_equity` calculates PnL but doesn't return the list of processed trades with PnL.
    # Let's modify the call to reconstruct_equity slightly or just duplicate the logic for breakdown here.
    # Duplication is safer for a one-off script than modifying core lib again.
    
    print("Analyzing Trade Distributions...")
    
    pair_stats = {}
    side_stats = {'BUY': {'count': 0, 'pnl': 0.0}, 'SELL': {'count': 0, 'pnl': 0.0}}
    
    # Re-run simulation logic to capture details
    # Fixed Params
    trade_size = 0.04
    comm_bps = 0.6 
    
    active_trades = []
    events = []
    
    # Prepare Events
    for t in cands_processed:
        t_clone = t.copy()
         # Ensure UTC
        ex = t_clone['sim_exit_time']
        if ex.tzinfo is None and t_clone['time'].tzinfo is not None:
             ex = ex.replace(tzinfo=np.unique([t_clone['time'].tzinfo])[0]) # match entry tz
             
        events.append({'time': t_clone['time'], 'type': 'ENTRY', 'trade': t_clone})
        events.append({'time': ex, 'type': 'EXIT', 'trade': t_clone})
        
    events.sort(key=lambda x: x['time'])
    
    current_equity = cfg.INITIAL_BALANCE
    total_gross = 0
    total_net = 0
    
    rates = {
        'JPY': 145.0, 'CAD': 1.35, 'CHF': 0.88, 'GBP': 1.25, 
        'AUD': 0.65, 'NZD': 0.60, 'SGD': 1.34
    }
    
    for ev in events:
        if ev['type'] == 'ENTRY':
            # Cap Check
            current_lots = len(active_trades) * trade_size
            if current_lots + trade_size > cfg.MAX_TOTAL_OPEN_LOTS:
                continue
            active_trades.append(ev['trade'])
            
        elif ev['type'] == 'EXIT':
            trade = ev['trade']
            if trade in active_trades:
                active_trades.remove(trade)
                
                # Metrics
                pair = trade['pair']
                side = trade['type']
                
                gross = trade['gross_pnl_bps']
                cost = comm_bps
                if trade['result'] in ['LOSS', 'TIMEOUT']: cost += trade['exit_spread_bps']
                
                net_bps = gross - cost # - slip (0)
                
                # Conversion (Match ftmo_sim.py logic)
                contract_size = cfg.SYMBOLS[pair]['contract_size']
                is_jpy = 'JPY' in pair
                pip_val_unit = 0.01 if is_jpy else 0.0001
                
                quote_val = net_bps * pip_val_unit * contract_size * trade_size
                val_usd = 0.0
                
                if pair.endswith('USD'): val_usd = quote_val
                elif pair.startswith('USD'): val_usd = quote_val / trade['price']
                else:
                    q = pair[3:]
                    if q in rates:
                        if q in ['GBP','AUD','NZD']: val_usd = quote_val * rates[q]
                        else: val_usd = quote_val / rates[q]
                    else: val_usd = quote_val
                
                # Aggregation
                if pair not in pair_stats: pair_stats[pair] = {'count': 0, 'pnl': 0.0}
                pair_stats[pair]['count'] += 1
                pair_stats[pair]['pnl'] += val_usd
                
                side_stats[side]['count'] += 1
                side_stats[side]['pnl'] += val_usd
                
    # Report
    print("\n=== Pair Distribution ===")
    pairs_sorted = sorted(pair_stats.items(), key=lambda x: x[1]['pnl'], reverse=True)
    for p, s in pairs_sorted:
        print(f"{p}: {s['count']} Trades, PnL: ${s['pnl']:.2f}")
        
    print("\n=== Side Distribution ===")
    for s, data in side_stats.items():
        print(f"{s}: {data['count']} Trades, PnL: ${data['pnl']:.2f}")
        
    print("\n=== Summary (0.04 Lots + Correct Conversion) ===")
    print(f"Total PnL: ${sum([s['pnl'] for s in side_stats.values()]):.2f}")

if __name__ == "__main__":
    analyze_distributions()
