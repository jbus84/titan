
import sys
import os
import polars as pl
import pandas as pd
import numpy as np

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src/analysis')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src/ftmo')))

from src.core import titan_config as t_cfg
from ftmo_sim import precompute_trade_outcomes

def analyze_regime():
    print("=== Regime & Volatility Analysis ===")
    
    # 1. Load Signals (Retrained has most robust data)
    path = 'src/ftmo/signals_2025_retrained.parquet'
    if not os.path.exists(path):
        path = 'src/ftmo/signals_2025.parquet'
        
    print(f"Loading {path}...")
    df = pl.read_parquet(path)
    
    # Check if 'vol_1h' exists
    if 'vol_1h' not in df.columns:
        print("Error: vol_1h not in signal file.")
        return
        
    # Group by Month: PnL vs Vol
    # We need to compute PnL first.
    
    candidates = []
    print(f"Calculating PnL...")
    for row in df.iter_rows(named=True):
        if row['pair'] in t_cfg.EXCLUDED_PAIRS: continue
        
        candidates.append({
            'time': row['timestamp'],
            'price': row['close'],
            'type': row['side'],
            'tp': row['tp'],
            'sl': row['sl'],
            'vol': row['vol_1h'],
            'pair': row['pair'],
            'yyyymm': row['timestamp'].strftime('%Y%m')
        })
        
    candidates = precompute_trade_outcomes(candidates)
    
    monthly_data = {}
    
    for t in candidates:
        if 'gross_pnl_bps' not in t: continue
        
        net = t['gross_pnl_bps'] - 0.5 - t.get('exit_spread_bps', 0.0)
        month = t['time'].strftime('%Y-%m')
        
        if month not in monthly_data:
            monthly_data[month] = {'pnl': [], 'vol': []}
            
        monthly_data[month]['pnl'].append(net)
        monthly_data[month]['vol'].append(t['vol'])
        
    print(f"\n{'Month':<10} | {'PnL (BPS)':<10} | {'Avg Vol (1h)':<12} | {'Trades':<8}")
    print("-" * 50)
    
    # Analyze
    vols = []
    pnls = []
    
    for m in sorted(monthly_data.keys()):
        pnl = sum(monthly_data[m]['pnl'])
        avg_vol = np.mean(monthly_data[m]['vol'])
        count = len(monthly_data[m]['pnl'])
        
        vols.append(avg_vol)
        pnls.append(pnl)
        
        print(f"{m:<10} | {pnl:<10.0f} | {avg_vol:<12.4f} | {count:<8}")
        
    # Correlation
    if len(vols) > 1:
        corr = np.corrcoef(vols, pnls)[0, 1]
        print(f"\nCorrelation (PnL vs Vol): {corr:.4f}")
        
        if corr > 0.5:
            print("STRONG RELATIONSHIP: High Volatility = High Profit.")
            print("Recommendation: Disable strategy when Volatility < Threshold.")
        elif corr < -0.5:
            print("INVERSE RELATIONSHIP: Low Volatility = High Profit.")
        else:
            print("WEAK RELATIONSHIP: Volatility alone does not explain performance.")
            
    # Granular Analysis: PnL of Low Vol Trades vs High Vol Trades
    # Percentiles
    all_vols = []
    all_pnls = []
    for t in candidates:
        if 'gross_pnl_bps' in t:
            all_vols.append(t['vol'])
            # Calc net
            all_pnls.append(t['gross_pnl_bps'] - 0.5 - t.get('exit_spread_bps', 0.0))
            
    df_trades = pd.DataFrame({'vol': all_vols, 'pnl': all_pnls})
    df_trades['vol_bin'] = pd.qcut(df_trades['vol'], 5)
    
    print("\nPerformance by Volatility Quintile:")
    print(df_trades.groupby('vol_bin')['pnl'].agg(['count', 'sum', 'mean']))
    
    # "Reaction Speed"
    print("\n Reaction Speed Analysis:")
    print(" Since we use 'vol_1h' (current hour volatility), we react INSTANTLY.")
    print(" If we filter trades where vol_1h < Threshold, we avoid the regime immediately.")

if __name__ == "__main__":
    analyze_regime()
