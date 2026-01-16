import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_drivers(name, csv_path):
    print(f"\n=== Analysis for {name} ===")
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"File not found: {csv_path}")
        return

    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['hour'] = df['timestamp'].dt.hour
    df['abs_lag'] = df['avg_lag'].abs()
    
    # 1. Intraday Seasonality
    print("\n--- Intraday Seasonality (UTC) ---")
    hourly = df.groupby('hour').agg({
        'avg_lag': 'mean',
        'abs_lag': 'mean',
        'dtw_dist': 'mean'
    })
    
    # Identify "Futures Lead" hours (Mean Lag > 0) vs "Spot Lead" hours (Mean Lag < 0)
    # Print top 5 hours for Lag Magnitude
    print("Top 5 Volatile Lag Hours (High Abs Lag):")
    print(hourly.sort_values('abs_lag', ascending=False).head(5)[['avg_lag', 'abs_lag']])
    
    # 2. Volatility Regime
    # Bin Volatility (vol_f) into Quartiles
    df['vol_bin'] = pd.qcut(df['vol_f'], q=5, labels=['Very Low', 'Low', 'Med', 'High', 'Extreme'])
    
    print("\n--- Lag by Volatility Regime ---")
    vol_analysis = df.groupby('vol_bin', observed=True).agg({
        'avg_lag': 'mean',
        'abs_lag': 'mean',
        'dtw_dist': 'mean'
    })
    print(vol_analysis)
    
    # 3. Correlation
    corr_vol = df['abs_lag'].corr(df['vol_f'])
    corr_dist = df['dtw_dist'].corr(df['vol_f'])
    print(f"\nCorrelation(Abs Lag, Vol): {corr_vol:.4f}")
    print(f"Correlation(DTW Dist, Vol): {corr_dist:.4f}")

    # 4. "High Lag" Probability per hour
    # Prob(Lag > 2 min)
    df['high_lag'] = df['avg_lag'] > 2
    prob_hourly = df.groupby('hour')['high_lag'].mean()
    
    print("\nHours with Highest Probability of Futures Leading (>2m):")
    print(prob_hourly.sort_values(ascending=False).head(5))

def main():
    analyze_drivers("GOLD (GC vs XAU)", "data/dtw_regime_scan.csv")
    analyze_drivers("EUR (6E vs EURUSD)", "data/dtw_scan_eur.csv")

if __name__ == "__main__":
    main()
