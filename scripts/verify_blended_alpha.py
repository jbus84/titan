
import polars as pl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from datetime import datetime, timedelta

# Add project root
sys.path.append(os.getcwd())
from src.strategy.ftmo_sim import precompute_trade_outcomes
from src.strategy.irs_generator import IRSGenerator
from src.forge.train import TitanTrainer

def simulate_blended_portfolio():
    print("=== Blended Portfolio Simulation (Trend + IRS) ===\n")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # 1. Generate Structural (IRS) Signals at 1H
    df_pivoted = df.select(["timestamp", "pair", "close"])
    df_1h = df_pivoted.group_by_dynamic("timestamp", every="1h", group_by="pair").agg(pl.col("close").last())
    pdf_1h = df_1h.pivot(index="timestamp", on="pair", values="close").to_pandas()
    pdf_1h = pdf_1h.set_index("timestamp").sort_index().ffill().dropna()
    
    irs_gen = IRSGenerator(timeframe_hours=1.0)
    irs_signals = irs_gen.generate_signals(pdf_1h, threshold=2.0)
    
    # 2. Extract IRS Trade Candidates
    irs_trades = []
    targets = ['EURGBP', 'GBPUSD', 'AUDUSD']
    for pair in targets:
        if f"{pair}_SIGNAL" not in irs_signals.columns: continue
        sigs = irs_signals[f"{pair}_SIGNAL"]
        z_scores = irs_signals[f"{pair}_Z"]
        
        position = 0
        entry_idx = 0
        
        for i in range(len(sigs)):
            s = sigs.iloc[i]
            z = z_scores.iloc[i]
            ts = sigs.index[i]
            
            if position == 0:
                if s != 0:
                    position = s
                    entry_idx = i
            else:
                # Exit on Z crossing 0
                if (position == 1 and z >= 0) or (position == -1 and z <= 0):
                    entry_ts = sigs.index[entry_idx]
                    duration_hrs = (ts - entry_ts).total_seconds() / 3600.0
                    irs_trades.append({
                        'pair': pair, 'time': entry_ts, 'price': pdf_1h[pair].iloc[entry_idx], 
                        'type': 'BUY' if position == 1 else 'SELL', 
                        'tp': 1000, 'sl': 1000, 'timeout_hours': max(1.0, duration_hrs), 'strat': 'IRS_Structural',
                        'yyyymm': entry_ts.strftime('%Y%m')
                    })
                    position = 0
                    
    # 3. Simulate a Proxy Trend Model (Directional Specialist)
    # We'll use a simple SMA crossover as a proxy for the Trend Specialist 
    # (since loading the full GNN for all pairs is slow here)
    trend_trades = []
    for pair in targets:
        prices = pdf_1h[pair]
        sma_fast = prices.rolling(24).mean() # 1 Day
        sma_slow = prices.rolling(120).mean() # 5 Days
        
        for i in range(120, len(prices)):
            # Entry on crossover
            if sma_fast.iloc[i-1] < sma_slow.iloc[i-1] and sma_fast.iloc[i] > sma_slow.iloc[i]:
                # Trend BUY
                trend_trades.append({
                    'pair': pair, 'time': prices.index[i], 'price': prices.iloc[i], 'type': 'BUY',
                    'tp': 100, 'sl': 100, 'timeout_hours': 24, 'strat': 'Trend_Directional',
                    'yyyymm': prices.index[i].strftime('%Y%m')
                })
            elif sma_fast.iloc[i-1] > sma_slow.iloc[i-1] and sma_fast.iloc[i] < sma_slow.iloc[i]:
                # Trend SELL
                trend_trades.append({
                    'pair': pair, 'time': prices.index[i], 'price': prices.iloc[i], 'type': 'SELL',
                    'tp': 100, 'sl': 100, 'timeout_hours': 24, 'strat': 'Trend_Directional',
                    'yyyymm': prices.index[i].strftime('%Y%m')
                })

    # 4. Filter OOS (2022+)
    irs_oos = [t for t in irs_trades if t['time'].year >= 2022]
    trend_oos = [t for t in trend_trades if t['time'].year >= 2022]
    
    print(f"OOS Signal Counts (2022+):")
    print(f"  Structural (IRS): {len(irs_oos)}")
    print(f"  Directional (Trend): {len(trend_oos)}")
    
    # 5. Execute Outcomes
    print("\nAuditing Structural Trades...")
    irs_results = precompute_trade_outcomes(irs_oos)
    
    print("\nAuditing Directional Trades...")
    trend_results = precompute_trade_outcomes(trend_oos)
    
    # 6. Analysis
    res_irs = pd.DataFrame(irs_results)
    res_trend = pd.DataFrame(trend_results)
    
    res_irs['net_pnl'] = res_irs['gross_pnl_bps'] - 0.5
    res_trend['net_pnl'] = res_trend['gross_pnl_bps'] - 0.5
    
    # Combine the streams
    res_irs['time'] = pd.to_datetime(res_irs['time'])
    res_trend['time'] = pd.to_datetime(res_trend['time'])
    
    all_pnl = pd.concat([
        res_irs[['time', 'net_pnl']].assign(source='IRS'),
        res_trend[['time', 'net_pnl']].assign(source='Trend')
    ]).sort_values('time')
    
    print("\nPortfolio Performance Summary:")
    print(f"  IRS Alpha:   {res_irs['net_pnl'].sum():.2f} BPS")
    print(f"  Trend Alpha: {res_trend['net_pnl'].sum():.2f} BPS")
    print(f"  Combined:    {all_pnl['net_pnl'].sum():.2f} BPS")
    
    # Plotting
    os.makedirs("data/plots/blended", exist_ok=True)
    plt.figure(figsize=(12, 6))
    plt.plot(res_irs.sort_values('time')['net_pnl'].cumsum(), label='Structural (IRS)')
    plt.plot(res_trend.sort_values('time')['net_pnl'].cumsum(), label='Directional (Trend)')
    plt.plot(all_pnl['net_pnl'].cumsum(), label='Blended Portfolio', linewidth=2, color='black')
    plt.title("Titan 2.0 Blended Portfolio Equity Curve (2022-2025)")
    plt.ylabel("BPS")
    plt.legend()
    plt.grid(True)
    plt.savefig("data/plots/blended/portfolio_equity.png")
    plt.close()
    
    # Save image for walkthrough
    os.makedirs("/Users/danielfisher/.gemini/antigravity/brain/52c048d2-26fb-4f35-822c-e209badf3627", exist_ok=True)
    os.system("cp data/plots/blended/portfolio_equity.png /Users/danielfisher/.gemini/antigravity/brain/52c048d2-26fb-4f35-822c-e209badf3627/portfolio_equity.png")

if __name__ == "__main__":
    simulate_blended_portfolio()
