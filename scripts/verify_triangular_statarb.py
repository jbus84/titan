
import polars as pl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from datetime import datetime, timezone

# Add project root
sys.path.append(os.getcwd())
from src.strategy.ftmo_sim import precompute_trade_outcomes
from src.forge.train import TitanTrainer

def simulate_triangular_convergence():
    print("=== Triangular Convergence Prototype (Phase 87.3 Refined) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # We need EURUSD, GBPUSD, EURGBP
    needed = ["EURUSD", "GBPUSD", "EURGBP"]
    df_tri = df.filter(pl.col("pair").is_in(needed)).select(["timestamp", "pair", "close"])
    
    # Pivot to align
    pdf = df_tri.pivot(index="timestamp", on="pair", values="close").to_pandas()
    pdf = pdf.set_index("timestamp").sort_index().ffill().dropna()
    
    # 1. Theoretical Price
    # EURGBP = EURUSD / GBPUSD
    pdf['theory_eurgbp'] = pdf['EURUSD'] / pdf['GBPUSD']
    
    # 2. Percentage Divergence (Basis Points)
    pdf['divergence_bps'] = (pdf['EURGBP'] - pdf['theory_eurgbp']) / pdf['theory_eurgbp'] * 10000
    
    # 3. Z-Score of Divergence (Rolling 1D window - 96 15m bars)
    window = 96
    pdf['rolling_mean'] = pdf['divergence_bps'].rolling(window=window).mean()
    pdf['rolling_std'] = pdf['divergence_bps'].rolling(window=window).std()
    pdf['z_score'] = (pdf['divergence_bps'] - pdf['rolling_mean']) / pdf['rolling_std']
    
    print("\nDivergence BPS Statistics:")
    print(pdf['divergence_bps'].describe())
    
    # 4. Simulation
    all_trade_candidates = []
    position = 0 # 1: Market EURGBP > Theory (Long Theory, Short Market), -1: vice versa
    entry_idx = 0
    
    # Threshold for entry
    entry_th = 2.0
    
    for i in range(len(pdf)):
        z = pdf['z_score'].iloc[i]
        if pd.isna(z): continue
        
        ts = pdf.index[i]
        
        if position == 0:
            if z > entry_th:
                # Market is too high relative to theory
                position = 1
                entry_idx = i
            elif z < -entry_th:
                # Market is too low relative to theory
                position = -1
                entry_idx = i
        
        # Exit: Z returns to 0
        elif position == 1:
            if z <= 0:
                entry_ts = pdf.index[entry_idx]
                duration_hrs = (ts - entry_ts).total_seconds() / 3600.0
                
                # Trade Market EURGBP (SELL)
                all_trade_candidates.append({
                    'pair': 'EURGBP', 'time': entry_ts, 'price': pdf['EURGBP'].iloc[entry_idx], 'type': 'SELL', 
                    'tp': 1000, 'sl': 1000, 'timeout_hours': max(1.0, duration_hrs), 'strat': 'TriArb',
                    'yyyymm': entry_ts.strftime('%Y%m')
                })
                # Trade Theory (Long EURUSD, Short GBPUSD)
                # For simplicity, we'll just model the EURGBP reversion as it's the most direct leg.
                position = 0
        elif position == -1:
            if z >= 0:
                entry_ts = pdf.index[entry_idx]
                duration_hrs = (ts - entry_ts).total_seconds() / 3600.0
                
                # Trade Market EURGBP (BUY)
                all_trade_candidates.append({
                    'pair': 'EURGBP', 'time': entry_ts, 'price': pdf['EURGBP'].iloc[entry_idx], 'type': 'BUY', 
                    'tp': 1000, 'sl': 1000, 'timeout_hours': max(1.0, duration_hrs), 'strat': 'TriArb',
                    'yyyymm': entry_ts.strftime('%Y%m')
                })
                position = 0

    if not all_trade_candidates:
        print("No trades generated.")
        return

    # Filter OOS
    oos_trades = [t for t in all_trade_candidates if t['time'].year >= 2022]
    print(f"\nOOS Trade Signals (2022+): {len(oos_trades)}")
    
    results = precompute_trade_outcomes(oos_trades)
    if not results: return
    
    res_df = pd.DataFrame(results)
    res_df['net_pnl'] = res_df['gross_pnl_bps'] - 0.5
    
    print("\nTriangular Convergence Performance (2022-2025):")
    print(f"  Total Trades: {len(res_df)}")
    print(f"  Win Rate:     {(res_df['net_pnl'] > 0).mean():.2%}")
    print(f"  Total Alpha:  {res_df['net_pnl'].sum():.2f} BPS")
    print(f"  Avg BPS/Trade: {res_df['net_pnl'].mean():.2f}")
    
    # Plotting
    os.makedirs("data/plots/statarb", exist_ok=True)
    plt.figure(figsize=(12, 6))
    plt.plot(res_df.sort_values('time')['net_pnl'].cumsum())
    plt.title("TriArb Prototype Equity Curve (2022-2025)")
    plt.savefig("data/plots/statarb/triarb_equity_curve.png")
    plt.close()

if __name__ == "__main__":
    simulate_triangular_convergence()
