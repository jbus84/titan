
import polars as pl
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import sys

# Add project root
sys.path.append(os.getcwd())
from src.forge.train import TitanTrainer

def analyze_pair_correlations():
    print("=== Cross-Pair Correlation EDA (Phase 87.1) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Pivoting to get close prices for all pairs in columns
    # We want Daily bars for long-term correlation
    print("Resampling and Pivoting to long-term horizons...")
    
    # Group by pair and resample to 1H and 1D
    df_pivoted = df.select(["timestamp", "pair", "close"])
    
    # For correlation, we need aligned timestamps. 
    # Let's use 1H bars to maintain some granularity while looking for long-term ties.
    df_1h = df_pivoted.group_by_dynamic("timestamp", every="1h", group_by="pair").agg(pl.col("close").last())
    
    # Pivot
    pdf_1h = df_1h.pivot(index="timestamp", on="pair", values="close").to_pandas()
    pdf_1h = pdf_1h.set_index("timestamp").sort_index()
    
    # Fill NAs for correlation calculation
    pdf_1h = pdf_1h.ffill()
    
    # 1. Full Period Correlation Matrix
    corr_matrix = pdf_1h.corr()
    
    os.makedirs("data/plots/statarb", exist_ok=True)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Titan Universe: 1H Close Correlation Matrix")
    plt.savefig("data/plots/statarb/correlation_matrix_1h.png")
    plt.close()
    
    # 2. Identify Top Correlated Pairs
    print("\nTop Correlated Pairs (Long-Term):")
    pairs = corr_matrix.unstack().sort_values(ascending=False)
    # Filter out same-pair correlation and duplicates
    unique_pairs = pairs[pairs < 1.0].drop_duplicates()
    print(unique_pairs.head(10))
    
    # 3. Analyze Rolling Correlation for top pair (e.g., EURUSD vs GBPUSD)
    pair1, pair2 = "EURUSD", "GBPUSD"
    if pair1 in pdf_1h.columns and pair2 in pdf_1h.columns:
        rolling_corr = pdf_1h[pair1].rolling(window=240).corr(pdf_1h[pair2]) # 240 hours ~ 10 days
        
        plt.figure(figsize=(12, 6))
        rolling_corr.plot()
        plt.title(f"Rolling 10-Day Correlation: {pair1} vs {pair2}")
        plt.axhline(rolling_corr.mean(), color='r', linestyle='--')
        plt.savefig(f"data/plots/statarb/rolling_corr_{pair1}_{pair2}.png")
        plt.close()
        
        # 4. Analyze the Spread
        # Simple Ratio Spread for now
        spread = pdf_1h[pair1] / pdf_1h[pair2]
        rolling_mean = spread.rolling(window=240).mean()
        rolling_std = spread.rolling(window=240).std()
        z_score = (spread - rolling_mean) / rolling_std
        
        plt.figure(figsize=(12, 6))
        z_score.plot()
        plt.title(f"Spread Z-Score (Ratio): {pair1} / {pair2}")
        plt.axhline(2.0, color='r', linestyle='--')
        plt.axhline(-2.0, color='r', linestyle='--')
        plt.axhline(0, color='black', alpha=0.5)
        plt.savefig(f"data/plots/statarb/spread_zscore_{pair1}_{pair2}.png")
        plt.close()
        
        print(f"\nSpread Z-Score Analysis ({pair1}/{pair2}):")
        print(f"  Mean: {z_score.mean():.4f}")
        print(f"  Std:  {z_score.std():.4f}")
        print(f"  % Time Z > 2.0:  {(z_score > 2.0).mean():.2%}")
        print(f"  % Time Z < -2.0: {(z_score < -2.0).mean():.2%}")

if __name__ == "__main__":
    analyze_pair_correlations()
