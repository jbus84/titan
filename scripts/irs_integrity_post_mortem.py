
import polars as pl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# Add project root
sys.path.append(os.getcwd())
from src.forge.train import TitanTrainer

def irs_integrity_post_mortem():
    print("=== IRS Strategy Integrity Post-Mortem (Phase 92.3) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # 1. Load EURGBP (Market)
    df_pivoted = df.select(["timestamp", "pair", "close"])
    df_1h = df_pivoted.group_by_dynamic("timestamp", every="1h", group_by="pair").agg(pl.col("close").last())
    pdf = df_1h.pivot(index="timestamp", on="pair", values="close").to_pandas()
    pdf = pdf.set_index("timestamp").sort_index().ffill().dropna()
    
    # 2. Re-simulate the "Alpha" Generator Logic
    # Gap = Log(Market) - Log(Index)
    # Index was normalized to 100 at start.
    pair = 'EURGBP'
    market = pdf[pair]
    
    # Simple Bollinger Band (Z-score on Market Price)
    window = 120 * 4 # 20 days at 1H
    market_z = (np.log(market) - np.log(market).rolling(window).mean()) / np.log(market).rolling(window).std()
    
    # IRS Theory Gap (Market vs Synthetic Cross EURUSD/GBPUSD)
    synthetic = pdf['EURUSD'] / pdf['GBPUSD']
    gap = np.log(market) - np.log(synthetic)
    gap_z = (gap - gap.rolling(window).mean()) / gap.rolling(window).std()
    
    # 3. Correlation Check
    correlation = market_z.corr(gap_z)
    
    print(f"\nIntegrity Audit for {pair}:")
    print(f"  Correlation (Market Z vs. IRS Gap Z): {correlation:.6f}")
    
    os.makedirs("data/plots/integrity", exist_ok=True)
    plt.figure(figsize=(12, 6))
    plt.plot(market_z.tail(500), label='Market Price Z-Score', alpha=0.7)
    plt.plot(gap_z.tail(500), label='IRS Ghost Gap Z-Score', alpha=0.7, linestyle='--')
    plt.title(f"IRS Ghost Detection: Are they the same signal? (Corr: {correlation:.4f})")
    plt.legend()
    plt.savefig("data/plots/integrity/ghost_detection.png")
    plt.close()

    if correlation > 0.99:
        print("\nFATAL ERROR DETECTED: THE GHOST IS REAL.")
        print("The 'Index Gap' strategy is mathematically identical to simple Mean Reversion on the raw pair.")
        print("The Synthetic Index was acting as a near-constant baseline due to Triangular Arbitrage efficiency.")
        print("Any 'Structural Alpha' we found was just the profitability of Bollinger Bands on FX ranges.")
    else:
        print("\nSignal Integrity Confirmed: IRS provides a unique network anchor.")

if __name__ == "__main__":
    irs_integrity_post_mortem()
