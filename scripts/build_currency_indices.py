
import polars as pl
import pandas as pd
import numpy as np
import os
import sys

# Add project root
sys.path.append(os.getcwd())
from src.forge.train import TitanTrainer

def build_currency_indices():
    print("=== Constructing Synthetic Currency Indices (Phase 88.1) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # We need to express all pairs in terms of a base (usually USD)
    # List of all available pairs in the universe
    all_pairs = df['pair'].unique().to_list()
    print(f"Total pairs in universe: {len(all_pairs)}")
    
    # Pivot to get and align close prices
    # We use 1D bars for index construction to avoid micro-noise
    df_pivoted = df.select(["timestamp", "pair", "close"])
    df_1d = df_pivoted.group_by_dynamic("timestamp", every="1d", group_by="pair").agg(pl.col("close").last())
    pdf = df_1d.pivot(index="timestamp", on="pair", values="close").to_pandas()
    pdf = pdf.set_index("timestamp").sort_index().ffill().dropna()
    
    # 1. Express everything as BASE/USD (or USD/BASE)
    # We want a "Unit Value" in USD for each currency
    # Currencies: EUR, GBP, JPY, AUD, CAD, CHF, NZD
    
    units = pd.DataFrame(index=pdf.index)
    units['USD'] = 1.0
    
    if 'EURUSD' in pdf.columns: units['EUR'] = pdf['EURUSD']
    if 'GBPUSD' in pdf.columns: units['GBP'] = pdf['GBPUSD']
    if 'USDJPY' in pdf.columns: units['JPY'] = 1.0 / pdf['USDJPY']
    if 'AUDUSD' in pdf.columns: units['AUD'] = pdf['AUDUSD']
    if 'USDCAD' in pdf.columns: units['CAD'] = 1.0 / pdf['USDCAD']
    if 'USDCHF' in pdf.columns: units['CHF'] = 1.0 / pdf['USDCHF']
    if 'NZDUSD' in pdf.columns: units['NZD'] = pdf['NZDUSD']
    if 'XAUUSD' in pdf.columns: units['XAU'] = pdf['XAUUSD']
    if 'XAGUSD' in pdf.columns: units['XAG'] = pdf['XAGUSD']
    if 'XBRUSD' in pdf.columns: units['XBR'] = pdf['XBRUSD']
    
    # Handle Crosses if missing direct USD pairs (though we have mostly USD pairs)
    if 'EURGBP' in pdf.columns and 'GBP' in units.columns and 'EUR' not in units.columns:
        units['EUR'] = pdf['EURGBP'] * units['GBP']
        
    print(f"Currency units normalized to USD (G11 Basket): {units.columns.tolist()}")
    
    # 2. Build the Indices
    # A simple Index for a currency is its value relative to an equal-weighted basket of others.
    # Let's use the geometric mean of its value against all others to ensure symmetry.
    
    indices = pd.DataFrame(index=units.index)
    curs = [c for c in units.columns if c != 'USD'] + ['USD']
    
    for c1 in curs:
        # Calculate cross rates for c1 against all other curs
        cross_rates = []
        for c2 in curs:
            if c1 == c2: continue
            # Value of c1 in terms of c2
            rate = units[c1] / units[c2]
            cross_rates.append(rate)
            
        # Index is the geometric mean of all its cross rates
        # This is essentially the trade-weighted value if weights are equal
        # Robust Phase 100: Use nanmean
        rates_matrix = np.array([r.values for r in cross_rates])
        mean_log = np.nanmean(np.log(rates_matrix), axis=0)
        indices[f"{c1}_INDEX"] = np.exp(mean_log)
        
    # Normalize indices to 100 at start
    indices = (indices / indices.iloc[0]) * 100
    
    print("\nIndex Construction Complete:")
    print(indices.tail())
    
    os.makedirs("data/processed", exist_ok=True)
    indices.to_parquet("data/processed/currency_indices_1d.parquet")
    print(f"Saved indices to data/processed/currency_indices_1d.parquet")
    
    # Plotting
    os.makedirs("data/plots/irs", exist_ok=True)
    plt = pd.plotting.register_matplotlib_converters()
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 8))
    for col in indices.columns:
        plt.plot(indices[col], label=col)
    plt.title("Synthetic Currency Indices (Normalized to 100)")
    plt.legend()
    plt.grid(True)
    plt.savefig("data/plots/irs/currency_indices_1d.png")
    plt.close()

if __name__ == "__main__":
    build_currency_indices()
