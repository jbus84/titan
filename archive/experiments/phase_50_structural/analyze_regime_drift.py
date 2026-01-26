
import polars as pl
import pandas as pd
import numpy as np
import os
import sys

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
except ImportError:
    print("Run from root")
    sys.exit(1)

def analyze_regime_drift():
    print("=== REGIME DRIFT ANALYSIS: 2024 vs 2025 ===")
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Analyze Signal Windows (15m)
    pdf = df.filter(pl.col('timestamp') >= pd.to_datetime("2024-01-01").tz_localize("UTC")).to_pandas()
    pdf['year'] = pdf['timestamp'].dt.year
    
    # Metrics to compare:
    # 1. Avg Efficiency Ratio (30m)
    # 2. Avg Volatility (1h)
    # 3. Avg Spread
    # 4. Signal Density (at T=0.55)
    
    # For Signal Density, we need the model
    import joblib
    model = joblib.load("models/production_cascade/vel_10.joblib")
    feats = model.feature_name_
    pdf['prob'] = model.predict_proba(pdf[feats].fillna(0))[:, 1]
    
    stats = pdf.groupby('year').agg({
        'efficiency_ratio_30m': 'mean',
        'vol_1h': 'mean',
        'avg_spread': 'mean',
        'prob': lambda x: (x >= 0.55).mean()
    }).rename(columns={'prob': 'signal_density_T55'})
    
    print("\nMarket Dynamics Comparison:")
    print(stats.to_markdown())
    
    # Check Win Rate of high-threshold signals specifically
    # using 'buy_label_10' (The ground truth)
    wr_stats = pdf[pdf['prob'] >= 0.55].groupby('year').agg({
        'buy_label_10': lambda x: (x == 1).mean(),
        'timestamp': 'count'
    }).rename(columns={'timestamp': 'signals', 'buy_label_10': 'theoretical_wr_T55'})
    
    print("\nTheoretical Precision (Label-based) at T=0.55:")
    print(wr_stats.to_markdown())

if __name__ == "__main__":
    analyze_regime_drift()
