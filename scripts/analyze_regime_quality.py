
import polars as pl
import pandas as pd
import numpy as np
import sys
import os

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
except ImportError:
    print("Run from root")
    sys.exit(1)

def analyze_regime_quality():
    print("=== Analyzing Regime Quality: April 2025 vs The Rest ===")
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # We want features and targets
    pdf = df.filter(pl.col('timestamp') >= pd.to_datetime("2025-01-01").tz_localize("UTC")).to_pandas()
    
    # Define High Velocity (Matching Blueprint)
    hv_mask = (pdf['avg_dur_5bps'] < 3.3) & (pdf['avg_dur_3bps'] < 2.5)
    hv_df = pdf[hv_mask].copy()
    
    # Split: April vs Others
    hv_df['is_april'] = hv_df['timestamp'].dt.month == 4
    
    # Key Metrics:
    # 1. Efficiency Ratio (Trend Persistence)
    # 2. Realized Win Rate of 'buy_label_5' (The Truth)
    # 3. Label Alpha (Net BPS per bar in regime)
    
    results = hv_df.groupby('is_april').agg({
        'efficiency_ratio_30m': 'mean',
        'vol_1h': 'mean',
        'buy_label_5': lambda x: (x == 1).mean(), # Truth WR
        'avg_spread': 'mean'
    }).rename(index={True: 'April (The Drain)', False: 'Expected (Good)'})
    
    print("\nRegime Statistics (High Velocity Only):")
    print(results.to_markdown())
    
    # Check "Why did the model fail?"
    # If Truth WR is high in April, but MRM report shows loss => Simulator bug.
    # If Truth WR is low in April (matching our report) => The Regime became "unprofitable" despite being "fast".
    
    print("\n--- Summary ---")
    if results.loc['April (The Drain)', 'buy_label_5'] < 0.4:
        print("Conclusion: The market in April was 'Fast Noise'. High speed, but low directional alpha.")
    else:
        print("Conclusion: The market in April was still profitable (per labels).")

if __name__ == "__main__":
    analyze_regime_quality()
