import polars as pl
import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.core import ftmo_config as cfg
from ftmo_sim import precompute_trade_outcomes, get_usd_conversion_rate

def analyze_pair_edge():
    print("=== Analyzing Edge Distribution by Pair ===")
    
    # 1. Load Signals
    signal_path = os.path.join(os.path.dirname(__file__), 'signals_2025.parquet')
    df_signals = pl.read_parquet(signal_path)
    
    candidates = []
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
        
    # Precompute outcomes (wins/losses)
    candidates = precompute_trade_outcomes(candidates)
    
    # Analyze by Pair
    pair_stats = {}
    
    print("\nCalculating metrics...")
    for c in candidates:
        pair = c['pair']
        if pair not in pair_stats:
            pair_stats[pair] = {'wins': 0, 'losses': 0, 'total': 0, 'bps_pnl': 0.0, 'sample_price': c['price']}
            
        stats = pair_stats[pair]
        stats['total'] += 1
        if c['result'] == 'WIN':
            stats['wins'] += 1
            stats['bps_pnl'] += c['gross_pnl_bps'] # Ignore spread for raw edge check? No, include expected spread.
        else:
            stats['losses'] += 1
            # Loss pays spread
            stats['bps_pnl'] += (c['gross_pnl_bps'] - c['exit_spread_bps'])
            
    # Compile Table
    data = []
    for pair, stats in pair_stats.items():
        wr = (stats['wins'] / stats['total']) * 100 if stats['total'] > 0 else 0
        avg_bps = stats['bps_pnl'] / stats['total'] if stats['total'] > 0 else 0
        
        # Calculate USD Value of 1 Lot Risk (10bps)
        # Risk = 10bps * Price * Contract
        contract = cfg.SYMBOLS[pair]['contract_size']
        price = stats['sample_price']
        rate_to_usd = get_usd_conversion_rate(pair, price)
        
        # Value of 10bps move in USD per 1 Lot
        volatility_cost_usd = (10.0 / 10000.0) * price * contract * rate_to_usd
        
        data.append({
            'Pair': pair,
            'Count': stats['total'],
            'WinRate': wr,
            'AvgBPS': avg_bps,
            'Risk(10bps)_USD': volatility_cost_usd,
            'Exp_USD_Per_Lot': (avg_bps/10000.0) * price * contract * rate_to_usd
        })
        
    df = pd.DataFrame(data)
    df = df.sort_values('Exp_USD_Per_Lot', ascending=False)
    
    print(df.to_string(index=False, float_format="%.2f"))
    print("\nCorrelation Analysis:")
    print(f"Correlation (Risk Cost vs Expectancy): {df['Risk(10bps)_USD'].corr(df['Exp_USD_Per_Lot']):.2f}")

if __name__ == "__main__":
    analyze_pair_edge()
