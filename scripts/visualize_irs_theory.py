
import polars as pl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
from scipy.stats import norm

# Add project root
sys.path.append(os.getcwd())
from src.forge.train import TitanTrainer

def visualize_irs_theory():
    print("=== IRS Theoretical Validation Visualization (Phase 92.1) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # 1. Resample to 1H for High-Fidelity Signal Analysis
    df_pivoted = df.select(["timestamp", "pair", "close"])
    df_1h = df_pivoted.group_by_dynamic("timestamp", every="1h", group_by="pair").agg(pl.col("close").last())
    pdf = df_1h.pivot(index="timestamp", on="pair", values="close").to_pandas()
    pdf = pdf.set_index("timestamp").sort_index().ffill().dropna()
    
    # 2. Recalculate Indices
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
    for c in curs:
        log_rates = [np.log(units[c] / units[c2]) for c2 in curs if c != c2]
        indices[f"{c}_INDEX"] = np.exp(np.mean(log_rates, axis=0))

    # 3. Targeted Analysis: EURGBP (The "Structural Anchor" Poster Child)
    pair = 'EURGBP'
    market_price = pdf[pair]
    theory_price = indices['EUR_INDEX'] / indices['GBP_INDEX']
    gap = (np.log(market_price) - np.log(theory_price))
    gap_bps = (gap - gap.mean()) * 10000
    
    z_window = 120 # 5 days
    z_score = (gap_bps - gap_bps.rolling(z_window).mean()) / gap_bps.rolling(z_window).std()
    
    os.makedirs("data/plots/irs_theory", exist_ok=True)
    
    # PLOT 1: The Stationary Oscillator (Observation vs. Random Walk)
    plt.figure(figsize=(14, 8))
    plt.subplot(2, 1, 1)
    plt.plot(market_price / market_price.iloc[0], label="Market Price (Random Walk Trend)", alpha=0.6)
    plt.plot(theory_price / theory_price.iloc[0], label="Theoretical Price (Index Basket)", alpha=0.9, linestyle='--')
    plt.title(f"{pair}: Structural Cointegration (Observing the Ghost in the Network)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 1, 2)
    plt.plot(gap_bps, color='purple', label="Index Gap (Stationary Oscillator)")
    plt.axhline(0, color='black', alpha=0.5)
    plt.axhline(gap_bps.std() * 2, color='red', linestyle='--', alpha=0.5, label="+2 SD")
    plt.axhline(gap_bps.std() * -2, color='red', linestyle='--', alpha=0.5, label="-2 SD")
    plt.title(f"{pair}: The Index Gap (Average Magnitude: {np.abs(gap_bps).mean():.1f} BPS)")
    plt.ylabel("Basis Points")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("data/plots/irs_theory/oscillator_validation.png")
    
    # PLOT 2: The Distribution of "Structural Meat"
    plt.figure(figsize=(10, 6))
    sns.histplot(gap_bps.dropna(), kde=True, color='blue', bins=100)
    plt.axvline(gap_bps.mean(), color='red', linestyle='--', label='Mean Gap')
    plt.title(f"Distribution of {pair} Index Gap (BPS)")
    plt.xlabel("Divergence from Global Basket (BPS)")
    plt.legend()
    plt.savefig("data/plots/irs_theory/gap_distribution.png")

    # PLOT 3: The "Snap-Back" Asymmetry (Winner vs. Loser Profile)
    # We find an entry point (Z > 2) and track the average path
    entries = z_score[z_score > 2.0].index
    paths = []
    for entry in entries:
        idx = pdf.index.get_loc(entry)
        if idx + 48 < len(pdf):
            path = gap_bps.iloc[idx:idx+48].values
            paths.append(path - path[0])
    
    if paths:
        avg_path = np.mean(paths, axis=0)
        plt.figure(figsize=(10, 6))
        plt.plot(avg_path, color='green', linewidth=2, label="Average Snap-Back Path")
        plt.axhline(0, color='black', alpha=0.2)
        plt.title(f"{pair}: The 'Elastic Snap' (Average Reversion Path after Z > 2.0)")
        plt.xlabel("Hours Since Entry")
        plt.ylabel("BPS Change")
        plt.legend()
        plt.grid(True)
        plt.savefig("data/plots/irs_theory/snapback_event.png")

    print(f"Theory visuals saved to data/plots/irs_theory/")
    
    # Copy to artifact dir for walkthrough
    art_dir = "/Users/danielfisher/.gemini/antigravity/brain/52c048d2-26fb-4f35-822c-e209badf3627/theory_plots"
    os.makedirs(art_dir, exist_ok=True)
    os.system(f"cp data/plots/irs_theory/*.png {art_dir}/")

if __name__ == "__main__":
    visualize_irs_theory()
