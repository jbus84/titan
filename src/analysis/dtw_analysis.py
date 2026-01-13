"""
Phase 3: Dynamic Time Warping (DTW) Analysis
Quantifies the non-linear lag between Futures and Spot prices.
"""

import polars as pl
import numpy as np
from dtaidistance import dtw
from dtaidistance.dtw import warping_path

def dtw_analysis():
    print("=== DTW ANALYSIS: Futures vs Spot ===")
    
    # Load aligned data
    aligned = pl.read_parquet("data/aligned_futures_spot.parquet")
    
    # We'll analyze windows (e.g., 1-hour chunks) to see how the lag varies
    # DTW on the full dataset would be too slow and memory-intensive
    
    # Parameters
    window_size = 60  # 60 minutes (1 hour)
    sample_windows = 100  # Analyze 100 random windows
    
    # Get unique dates
    dates = aligned.select(pl.col("timestamp").dt.date().unique()).to_series().to_list()
    
    np.random.seed(42)
    selected_dates = np.random.choice(dates, min(50, len(dates)), replace=False)
    
    all_lags = []
    
    for date in selected_dates:
        day_data = aligned.filter(pl.col("timestamp").dt.date() == date)
        
        if len(day_data) < window_size * 2:
            continue
            
        # Sample a few windows from this day
        for _ in range(2):
            start_idx = np.random.randint(0, len(day_data) - window_size)
            window = day_data.slice(start_idx, window_size)
            
            futures_prices = window["futures_close"].to_numpy().astype(np.float64)
            spot_prices = window["spot_close"].to_numpy().astype(np.float64)
            
            # Normalize to [0, 1] for DTW
            futures_norm = (futures_prices - futures_prices.min()) / (futures_prices.max() - futures_prices.min() + 1e-8)
            spot_norm = (spot_prices - spot_prices.min()) / (spot_prices.max() - spot_prices.min() + 1e-8)
            
            try:
                # Get warping path
                path = warping_path(futures_norm, spot_norm)
                
                # Analyze path: For each futures index, what's the corresponding spot index?
                # If futures[i] maps to spot[j] and j > i, spot lags futures
                lags = [j - i for (i, j) in path]
                avg_lag = np.mean(lags)
                all_lags.append(avg_lag)
                
            except Exception as e:
                print(f"DTW failed for window: {e}")
                continue
    
    if len(all_lags) == 0:
        print("No valid DTW results!")
        return
        
    all_lags = np.array(all_lags)
    
    print(f"\nAnalyzed {len(all_lags)} windows")
    print(f"\n=== LAG STATISTICS (Positive = Spot lags Futures) ===")
    print(f"Mean Lag: {np.mean(all_lags):.2f} minutes")
    print(f"Median Lag: {np.median(all_lags):.2f} minutes")
    print(f"Std Lag: {np.std(all_lags):.2f} minutes")
    print(f"Min Lag: {np.min(all_lags):.2f} minutes")
    print(f"Max Lag: {np.max(all_lags):.2f} minutes")
    
    # Histogram
    print("\n=== LAG DISTRIBUTION ===")
    bins = np.arange(-10, 11)
    hist, _ = np.histogram(all_lags, bins=bins)
    for i, count in enumerate(hist):
        lag_val = bins[i]
        bar = "#" * (count // 2)
        print(f"{lag_val:4d} min | {bar} ({count})")
    
    # Interpretation
    print("\n=== INTERPRETATION ===")
    mean_lag = np.mean(all_lags)
    if mean_lag > 0.5:
        print(f"Spot LAGS Futures by ~{mean_lag:.1f} minutes on average.")
        print("Strategy: When Futures GNN signals, wait before entering Spot.")
    elif mean_lag < -0.5:
        print(f"Spot LEADS Futures by ~{-mean_lag:.1f} minutes (unexpected).")
    else:
        print("No significant lag detected. Prices move approximately together.")
    
    return all_lags

if __name__ == "__main__":
    dtw_analysis()
