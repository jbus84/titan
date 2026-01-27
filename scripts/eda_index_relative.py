
import polars as pl
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
import matplotlib.pyplot as plt
import os
import sys

# Add project root
sys.path.append(os.getcwd())
from src.forge.train import TitanTrainer

def eda_index_relative():
    print("=== Index-Relative Divergence EDA (Phase 88.2) ===")
    
    # 1. Load Data
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Resample to 4H for better signal-to-noise ratio in index trading
    df_pivoted = df.select(["timestamp", "pair", "close"])
    df_4h = df_pivoted.group_by_dynamic("timestamp", every="4h", group_by="pair").agg(pl.col("close").last())
    pdf = df_4h.pivot(index="timestamp", on="pair", values="close").to_pandas()
    pdf = pdf.set_index("timestamp").sort_index().ffill().dropna()
    
    # 2. Load Indices (Built at 1D, but we can interpolate or better yet, recalculate at 4H)
    # Let's recalculate at 4H for higher fidelity
    units = pd.DataFrame(index=pdf.index)
    units['USD'] = 1.0
    if 'EURUSD' in pdf.columns: units['EUR'] = pdf['EURUSD']
    if 'GBPUSD' in pdf.columns: units['GBP'] = pdf['GBPUSD']
    if 'USDJPY' in pdf.columns: units['JPY'] = 1.0 / pdf['USDJPY']
    if 'AUDUSD' in pdf.columns: units['AUD'] = pdf['AUDUSD']
    if 'USDCAD' in pdf.columns: units['CAD'] = 1.0 / pdf['USDCAD']
    if 'USDCHF' in pdf.columns: units['CHF'] = 1.0 / pdf['USDCHF']
    if 'NZDUSD' in pdf.columns: units['NZD'] = pdf['NZDUSD']
    
    curs = units.columns.tolist()
    
    indices = pd.DataFrame(index=units.index)
    for c1 in curs:
        cross_rates = []
        for c2 in curs:
            if c1 == c2: continue
            cross_rates.append(units[c1] / units[c2])
        indices[f"{c1}_INDEX"] = np.exp(np.mean([np.log(r) for r in cross_rates], axis=0))
        
    print(f"Indices recalculated at 4H timeframe.")
    
    # 3. Analyze Index Gaps
    # Gap = Pair / (BaseIndex / QuoteIndex)
    results = []
    
    # Target pairs to analyze
    target_pairs = [
        ('EURUSD', 'EUR', 'USD'),
        ('GBPUSD', 'GBP', 'USD'),
        ('USDJPY', 'USD', 'JPY'),
        ('AUDUSD', 'AUD', 'USD'),
        ('EURGBP', 'EUR', 'GBP'),
        ('EURJPY', 'EUR', 'JPY')
    ]
    
    for pair, c_base, c_quote in target_pairs:
        if pair not in pdf.columns: continue
        
        market_price = pdf[pair]
        theory_price = indices[f"{c_base}_INDEX"] / indices[f"{c_quote}_INDEX"]
        
        # We need to scale theory_price because indices were starting at 100
        # Let's just use the log ratio gap
        gap = np.log(market_price) - np.log(theory_price)
        
        # De-mean the gap (remove the structural offset)
        gap = gap - gap.mean()
        
        # Test Stationarity
        adf_res = adfuller(gap.dropna())
        adf_p = adf_res[1]
        
        # Rolling Z-Score (20 day window = 120 4H bars)
        window = 120
        z_score = (gap - gap.rolling(window).mean()) / gap.rolling(window).std()
        
        print(f"\nAnalyzing {pair}:")
        print(f"  ADF P-Value: {adf_p:.4f} ({'Stationary' if adf_p < 0.05 else 'Non-Stationary'})")
        print(f"  Average Gap (|BPS|): {np.abs(gap*10000).mean():.2f}")
        
        results.append({
            'Pair': pair,
            'ADF_P': adf_p,
            'Mean_Gap_BPS': np.abs(gap*10000).mean()
        })
        
        # Plotting
        os.makedirs("data/plots/irs/gaps", exist_ok=True)
        plt.figure(figsize=(12, 6))
        plt.subplot(2, 1, 1)
        plt.plot(gap * 10000)
        plt.title(f"{pair} Index Gap (BPS)")
        plt.axhline(0, color='r', linestyle='--')
        
        plt.subplot(2, 1, 2)
        plt.plot(z_score)
        plt.title(f"Z-Score (20D window)")
        plt.axhline(2, color='r', linestyle='--')
        plt.axhline(-2, color='r', linestyle='--')
        
        plt.tight_layout()
        plt.savefig(f"data/plots/irs/gaps/gap_{pair}.png")
        plt.close()

    summary_df = pd.DataFrame(results)
    print("\nSummary Results:")
    print(summary_df)

if __name__ == "__main__":
    eda_index_relative()
