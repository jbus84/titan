
import polars as pl
import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
import os
import sys
from datetime import datetime, timezone

# Add project root
sys.path.append(os.getcwd())
try:
    from src.strategy.ftmo_sim import precompute_trade_outcomes
except ImportError:
    print("Run from root")
    sys.exit(1)

from src.forge.train import TitanTrainer

def simulate_statarb():
    print("=== StatArb Prototype Simulation (Phase 87.3) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Resample to 4H
    df_pivoted = df.select(["timestamp", "pair", "close"])
    df_4h = df_pivoted.group_by_dynamic("timestamp", every="4h", group_by="pair").agg(pl.col("close").last())
    pdf_4h = df_4h.pivot(index="timestamp", on="pair", values="close").to_pandas()
    pdf_4h = pdf_4h.set_index("timestamp").sort_index().ffill().dropna()
    
    # Pairs to trade (The winners from Phase 87.2)
    trade_pairs = [
        ("AUDUSD", "NZDUSD"),
        ("GBPUSD", "EURUSD"),
        ("NZDCAD", "NZDUSD")
    ]
    
    all_trade_candidates = []
    
    for p1, p2 in trade_pairs:
        print(f"\nSimulating {p1} vs {p2}...")
        y = pdf_4h[p1]
        x = pdf_4h[p2]
        
        # 1. Rolling Hedge Ratio (Beta) - 60 Day Window (24/4 * 60 = 360 bars)
        window = 6 * 60 # approx 60 days
        
        rolling_cov = y.rolling(window).cov(x)
        rolling_var = x.rolling(window).var()
        betas = rolling_cov / rolling_var
        
        rolling_mean_y = y.rolling(window).mean()
        rolling_mean_x = x.rolling(window).mean()
        alphas = rolling_mean_y - betas * rolling_mean_x
        
        # 2. Spread and Z-Score
        spread = y - (betas * x) - alphas
        
        # Z-Score (Rolling 20-day window: 6 * 20 = 120 bars)
        z_window = 6 * 20
        rolling_spread_mean = spread.rolling(window=z_window).mean()
        rolling_spread_std = spread.rolling(window=z_window).std()
        z_score = (spread - rolling_spread_mean) / rolling_spread_std
        
        # 3. Signal Generation with Dynamic Exit
        position = 0
        entry_idx = 0
        
        for i in range(len(z_score)):
            z = z_score.iloc[i]
            if pd.isna(z) or pd.isna(betas.iloc[i]): continue
            
            ts = z_score.index[i]
            
            # Entry
            if position == 0:
                if z < -2.5: # Extreme Divergence
                    position = 1
                    entry_idx = i
                elif z > 2.5:
                    position = -1
                    entry_idx = i
            
            # Exit Logic: Crossing 0
            elif position == 1:
                if z >= 0:
                    entry_ts = z_score.index[entry_idx]
                    duration_hrs = (ts - entry_ts).total_seconds() / 3600.0
                    for pair, ptype in [(p1, 'BUY'), (p2, 'SELL')]:
                        all_trade_candidates.append({
                            'pair': pair, 'time': entry_ts, 'price': pdf_4h[pair].iloc[entry_idx], 'type': ptype, 
                            'tp': 1000, 'sl': 1000, 'timeout_hours': max(1.0, duration_hrs), 'strat': 'StatArb',
                            'yyyymm': entry_ts.strftime('%Y%m')
                        })
                    position = 0
            elif position == -1:
                if z <= 0:
                    entry_ts = z_score.index[entry_idx]
                    duration_hrs = (ts - entry_ts).total_seconds() / 3600.0
                    for pair, ptype in [(p1, 'SELL'), (p2, 'BUY')]:
                        all_trade_candidates.append({
                            'pair': pair, 'time': entry_ts, 'price': pdf_4h[pair].iloc[entry_idx], 'type': ptype, 
                            'tp': 1000, 'sl': 1000, 'timeout_hours': max(1.0, duration_hrs), 'strat': 'StatArb',
                            'yyyymm': entry_ts.strftime('%Y%m')
                        })
                    position = 0

    if not all_trade_candidates:
        print("No trades generated.")
        return

    print(f"\nTotal Trade Signals Generated: {len(all_trade_candidates)}")
    
    # We need to filter for out-of-sample years (2022-2025)
    oos_trades = [t for t in all_trade_candidates if t['time'].year >= 2022]
    print(f"OOS Trade Signals (2022+): {len(oos_trades)}")
    
    if not oos_trades:
        return

    # Run Simulation
    results = precompute_trade_outcomes(oos_trades)
    
    if not results:
        print("Simulation returned no results.")
        return
        
    res_df = pd.DataFrame(results)
    res_df['net_pnl'] = res_df['gross_pnl_bps'] - 0.5 # 0.5 BPS fee
    
    print("\nStatArb Prototype Performance (2022-2025):")
    print(f"  Total Trades: {len(res_df)}")
    print(f"  Win Rate:     {(res_df['net_pnl'] > 0).mean():.2%}")
    print(f"  Total Alpha:  {res_df['net_pnl'].sum():.2f} BPS")
    print(f"  Avg BPS/Trade: {res_df['net_pnl'].mean():.2f}")
    
    # Equity Curve
    res_df = res_df.sort_values('time')
    plt.figure(figsize=(12, 6))
    plt.plot(res_df['net_pnl'].cumsum())
    plt.title("StatArb Prototype Equity Curve (2022-2025)")
    plt.ylabel("Cumulative Alpha (BPS)")
    plt.grid(True)
    os.makedirs("data/plots/statarb", exist_ok=True)
    plt.savefig("data/plots/statarb/prototype_equity_curve.png")
    plt.close()

if __name__ == "__main__":
    simulate_statarb()
