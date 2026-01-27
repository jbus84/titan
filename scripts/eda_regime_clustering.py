
import polars as pl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
from datetime import datetime, timezone

# Add project root
sys.path.append(os.getcwd())
from src.forge.train import TitanTrainer

def analyze_regime_indicators():
    print("=== Regime Clustering Analysis (Phase 86.1) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # We care about Daily features (Macro context)
    macro_cols = [
        'rsi_1d', 'atr_1d', 'dist_sma50_1d', 'dist_weekly_1d',
        'vol_ratio_1d', 'efficiency_1d', 'wick_skew_1d', 'close_pos_1d', 'adx_1d'
    ]
    
    # Filter for valid columns only
    cols_to_use = [c for c in macro_cols if c in df.columns]
    
    # Add Year column for grouping
    df = df.with_columns([
        pl.col("timestamp").dt.year().alias("year")
    ])
    
    # Label Years by known regime
    # 2022, 2024 = TREND
    # 2023, 2025 = CHOP
    df = df.with_columns([
        pl.when(pl.col("year").is_in([2022, 2024])).then(pl.lit("TREND"))
          .when(pl.col("year").is_in([2023, 2025])).then(pl.lit("CHOP"))
          .otherwise(pl.lit("OTHER")).alias("regime_group")
    ])
    
    # Remove OTHER
    df = df.filter(pl.col("regime_group") != "OTHER")
    
    # Convert to Pandas for visualization
    pdf = df.select(["regime_group", "year"] + cols_to_use).to_pandas()
    
    # 1. Distribution Comparison
    print("\nCalculating Descriptive Stats per Regime...")
    stats = pdf.groupby("regime_group")[cols_to_use].agg(["mean", "std"])
    print(stats)
    
    # 2. Plot Overlapping Distributions
    os.makedirs("data/plots/regime_analysis", exist_ok=True)
    
    for col in cols_to_use:
        plt.figure(figsize=(10, 6))
        sns.kdeplot(data=pdf, x=col, hue="regime_group", fill=True, common_norm=False)
        plt.title(f"Distribution of {col}: Trend vs Chop")
        plt.savefig(f"data/plots/regime_analysis/dist_{col}.png")
        plt.close()
        
    # 3. Correlation with Year labels (Forward 25-bar PnL expectation?)
    # For now, just look at feature separation.
    
    print("\nRegime separation check (Absolute Mean Difference / Pooled Std):")
    for col in cols_to_use:
        m_t = stats.loc["TREND", (col, "mean")]
        m_c = stats.loc["CHOP", (col, "mean")]
        s_t = stats.loc["TREND", (col, "std")]
        s_c = stats.loc["CHOP", (col, "std")]
        
        separation = abs(m_t - m_c) / (np.sqrt((s_t**2 + s_c**2)/2))
        print(f"  {col:20}: {separation:.4f}")

    # 4. Target Label Correlation
    # Do these features predict if the INVERSE wins or the DIRECT wins?
    # Load labels
    labels_df = pl.read_parquet("data/processed/structural_labels.parquet")
    df_labeled = df.join(labels_df, on=["pair", "timestamp"], how="left")
    
    # Calculate "Inverse Win Edge" (1 if Inverse would win, 0 if Direct would win)
    # Actually, let's just use the direct label.
    # We want features that correlate with "Direct Win Density"
    
    print("\nFeature Correlation with Forward Success (Direct):")
    pdf_labeled = df_labeled.select(["buy_label_st100"] + cols_to_use).to_pandas()
    # Filter for trades (1=win, 0=loss, ignore 2=neutral)
    pdf_labeled = pdf_labeled[pdf_labeled["buy_label_st100"].isin([0, 1])]
    
    corr = pdf_labeled.corr()["buy_label_st100"].drop("buy_label_st100")
    print(corr.sort_values(ascending=False))

if __name__ == "__main__":
    analyze_regime_indicators()
