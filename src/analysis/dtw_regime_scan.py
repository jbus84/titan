import polars as pl
import numpy as np
import pandas as pd
from dtaidistance import dtw
from dtaidistance.dtw import warping_path
from tqdm import tqdm

def analyze_convergence(row, df_prices):
    """
    Given an anomaly window, check if prices converged in the NEXT window.
    """
    pass

import argparse

def scan_regimes():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, default='data/aligned_futures_spot.parquet')
    parser.add_argument('--output', type=str, default='data/dtw_regime_scan.csv')
    args = parser.parse_args()

    print(f"Loading Aligned Data from {args.input}...")
    df = pl.read_parquet(args.input)
    
    # Sort
    df = df.sort('timestamp')
    timestamps = df['timestamp'].to_numpy()
    fut = df['futures_close'].to_numpy()
    spot = df['spot_close'].to_numpy()
    
    # Parameters
    WINDOW_SIZE = 60 # 1 hour
    STRIDE = 30 # 30 mins
    
    results = []
    
    num_windows = (len(df) - WINDOW_SIZE) // STRIDE
    print(f"Scanning {num_windows} windows...")
    
    for i in tqdm(range(0, len(df) - WINDOW_SIZE, STRIDE)):
        ts_start = timestamps[i]
        ts_end = timestamps[i+WINDOW_SIZE-1]  # END of window = signal time
        
        chunk_f = fut[i : i+WINDOW_SIZE]
        chunk_s = spot[i : i+WINDOW_SIZE]
        
        # Normalize
        min_f, max_f = np.min(chunk_f), np.max(chunk_f)
        min_s, max_s = np.min(chunk_s), np.max(chunk_s)
        
        if (max_f == min_f) or (max_s == min_s):
            continue
            
        norm_f = (chunk_f - min_f) / (max_f - min_f)
        norm_s = (chunk_s - min_s) / (max_s - min_s)
        
        try:
            # Distance (Use generic distance, avoid fast C-optimized if missing)
            dist = dtw.distance(norm_f, norm_s)
            
            # Lag (Requires path)
            path = warping_path(norm_f, norm_s)
            lags = [j - i_idx for (i_idx, j) in path] # spot_idx - fut_idx
            avg_lag = np.mean(lags) 
             
            results.append({
                'timestamp': ts_end,  # FIXED: Use END of window (no lookahead)
                'dtw_dist': dist,
                'avg_lag': avg_lag,
                'spread_mean': np.mean(chunk_f - chunk_s),
                'vol_f': np.std(chunk_f),
                'vol_s': np.std(chunk_s)
            })
            
            if len(results) % 1000 == 0:
                print(f"Computed {len(results)} windows...")

            
        except Exception as e:
            if i < 1000: # Print first few errors
                print(f"Error at {i}: {e}")
            continue
            
    res_df = pd.DataFrame(results)
    res_df.to_csv(args.output, index=False)
    print(f"Saved scan results to {args.output}")
    
    # Analyze Extremes
    print("\n=== Scan Statistics ===")
    print(res_df.describe()[['dtw_dist', 'avg_lag']])
    
    # Identify "Futures Lead" events (Lag > 2 min)
    fut_leads = res_df[res_df['avg_lag'] > 2]
    print(f"\nEvents where Futures Lead (>2m lag): {len(fut_leads)}")
    
    # Identify "Spot Leads" events (Lag < -2 min)
    spot_leads = res_df[res_df['avg_lag'] < -2]
    print(f"Events where Spot Leads (<-2m lag): {len(spot_leads)}")
    
    # Correlation between Distance and Volatility?
    corr = res_df['dtw_dist'].corr(res_df['vol_f'])
    print(f"\nCorrelation(Distance, FutureVol): {corr:.4f}")

if __name__ == "__main__":
    scan_regimes()
