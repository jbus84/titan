"""
Phase 2: Cross-Correlation Analysis
Computes cross-correlation at various lags to find lead/lag relationship.
"""

import polars as pl
import numpy as np
from scipy import signal

def cross_correlation_analysis():
    print("=== CROSS-CORRELATION ANALYSIS ===")
    
    # Load aligned data
    aligned = pl.read_parquet("data/aligned_futures_spot.parquet")
    
    futures_ret = aligned["futures_ret"].to_numpy()
    spot_ret = aligned["spot_ret"].to_numpy()
    
    # Remove any NaNs
    mask = ~(np.isnan(futures_ret) | np.isnan(spot_ret))
    futures_ret = futures_ret[mask]
    spot_ret = spot_ret[mask]
    
    print(f"Samples: {len(futures_ret)}")
    
    # Compute cross-correlation at lags -60 to +60 minutes
    max_lag = 60
    lags = range(-max_lag, max_lag + 1)
    correlations = []
    
    for lag in lags:
        if lag < 0:
            # Negative lag: Futures leads (compare futures[:-lag] with spot[-lag:])
            corr = np.corrcoef(futures_ret[:lag], spot_ret[-lag:])[0, 1]
        elif lag > 0:
            # Positive lag: Spot leads (compare futures[lag:] with spot[:-lag])
            corr = np.corrcoef(futures_ret[lag:], spot_ret[:-lag])[0, 1]
        else:
            corr = np.corrcoef(futures_ret, spot_ret)[0, 1]
        correlations.append(corr)
    
    correlations = np.array(correlations)
    
    # Find peak
    peak_idx = np.argmax(correlations)
    peak_lag = lags[peak_idx]
    peak_corr = correlations[peak_idx]
    
    print(f"\nPeak Correlation: {peak_corr:.4f} at lag {peak_lag} minutes")
    
    if peak_lag < 0:
        print(f"  -> Futures LEADS Spot by {-peak_lag} minutes")
    elif peak_lag > 0:
        print(f"  -> Spot LEADS Futures by {peak_lag} minutes")
    else:
        print(f"  -> No significant lead/lag")
    
    # Print correlogram (subset)
    print("\n=== CORRELOGRAM ===")
    print("Lag | Correlation")
    for i in range(0, len(lags), 10):
        print(f"{lags[i]:4d} | {correlations[i]:.4f}")
    
    # Also check around the peak
    print("\n=== AROUND PEAK ===")
    for i in range(max(0, peak_idx-5), min(len(lags), peak_idx+6)):
        marker = " <-- PEAK" if i == peak_idx else ""
        print(f"{lags[i]:4d} | {correlations[i]:.4f}{marker}")
    
    return peak_lag, peak_corr

if __name__ == "__main__":
    cross_correlation_analysis()
