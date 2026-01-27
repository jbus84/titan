
import polars as pl
import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt

# Add project root
sys.path.append(os.getcwd())
from src.forge.train import TitanTrainer
from src.strategy.irs_generator import IRSGenerator

def audit_multi_asset_irs():
    print("=== IRS Multi-Asset Audit: Fiat-only vs. Multi-Asset (Phase 93.1) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # 1. Prepare 1H Data
    df_pivoted = df.select(["timestamp", "pair", "close"])
    df_1h = df_pivoted.group_by_dynamic("timestamp", every="1h", group_by="pair").agg(pl.col("close").last())
    pdf = df_1h.pivot(index="timestamp", on="pair", values="close").to_pandas()
    pdf = pdf.set_index("timestamp").sort_index().ffill().dropna()
    
    print(f"Dataset Range: {pdf.index.min()} to {pdf.index.max()}")
    print(f"Available assets: {pdf.columns.tolist()}")

    # 2. Version A: Fiat-only (G8)
    gen_fiat = IRSGenerator(timeframe_hours=1.0)
    gen_fiat.currencies = ['USD', 'EUR', 'GBP', 'JPY', 'AUD', 'CAD', 'CHF', 'NZD']
    sigs_fiat = gen_fiat.generate_signals(pdf)

    # 3. Version B: Multi-Asset (G8 + XAU + XAG)
    gen_multi = IRSGenerator(timeframe_hours=1.0)
    #currencies already includes XAU/XAG in the updated class
    sigs_multi = gen_multi.generate_signals(pdf)

    # 4. Comparative Analysis (EURGBP)
    target = 'EURGBP'
    fiat_z = sigs_fiat[f"{target}_Z"]
    multi_z = sigs_multi[f"{target}_Z"]
    
    # Metrics
    print(f"\nAnalysis for {target}:")
    print(f"  Fiat-only Z Volatility:  {fiat_z.std():.4f}")
    print(f"  Multi-Asset Z Volatility: {multi_z.std():.4f}")
    
    # PnL Simulation (Simple)
    def sim_pnl(sigs_df, pair_z_col):
        # Entry at Z > 2, Exit at Z = 0
        z = sigs_df[pair_z_col]
        close = pdf[target]
        ret = np.log(close).diff().shift(-1) # Forward returns
        
        pos = 0
        pnl = []
        for i in range(len(z)):
            val = z.iloc[i]
            if pos == 0:
                if val > 2.0: pos = -1
                elif val < -2.0: pos = 1
            elif pos == 1 and val >= 0: pos = 0
            elif pos == -1 and val <= 0: pos = 0
            
            pnl.append(pos * ret.iloc[i] if not np.isnan(ret.iloc[i]) else 0)
        
        return np.cumsum(pnl) * 10000

    pnl_fiat = sim_pnl(sigs_fiat, f"{target}_Z")
    pnl_multi = sim_pnl(sigs_multi, f"{target}_Z")

    print(f"\nEURGBP Cumulative Alpha (BPS):")
    print(f"  Fiat-only:   {pnl_fiat[-1]:.2f} BPS")
    print(f"  Multi-Asset: {pnl_multi[-1]:.2f} BPS")

    # Final Verification
    improvement = (pnl_multi[-1] / pnl_fiat[-1] - 1) * 100
    print(f"\nRelative Improvement: {improvement:+.2f}%")

    # Plot
    os.makedirs("data/plots/multi_asset", exist_ok=True)
    plt.figure(figsize=(12, 6))
    plt.plot(pnl_fiat, label='Fiat-only IRS', alpha=0.8)
    plt.plot(pnl_multi, label='Multi-Asset (XAU/XAG) IRS', alpha=0.8)
    plt.title(f"{target}: Impact of Metal Anchors on Structural Alpha")
    plt.ylabel("Cumulative BPS")
    plt.legend()
    plt.grid(True)
    plt.savefig("data/plots/multi_asset/irs_metal_comparison.png")
    
    # Copy to artifacts
    art_path = "/Users/danielfisher/.gemini/antigravity/brain/52c048d2-26fb-4f35-822c-e209badf3627/irs_metal_comparison.png"
    os.system(f"cp data/plots/multi_asset/irs_metal_comparison.png {art_path}")

if __name__ == "__main__":
    audit_multi_asset_irs()
