"""
Lag Persistence / Momentum Analysis
====================================
Test the hypothesis: If a dislocation STARTS (lag just crossed threshold),
does it CONTINUE or REVERT?

Key insight: The old strategy used 60-min DTW windows.
New idea: Use SHORT (5-min) windows to detect the START of a dislocation,
then bet on continuation.
"""

import pandas as pd
import numpy as np
from tqdm import tqdm
import polars as pl
from dtaidistance import dtw
from dtaidistance.dtw import warping_path

def compute_short_window_lag(fut, spot, window_size=5):
    """Compute DTW lag over a short (5-min) trailing window."""
    if len(fut) < window_size:
        return np.nan
    
    chunk_f = fut[-window_size:]
    chunk_s = spot[-window_size:]
    
    # Normalize
    min_f, max_f = np.min(chunk_f), np.max(chunk_f)
    min_s, max_s = np.min(chunk_s), np.max(chunk_s)
    
    if (max_f == min_f) or (max_s == min_s):
        return np.nan
        
    norm_f = (chunk_f - min_f) / (max_f - min_f)
    norm_s = (chunk_s - min_s) / (max_s - min_s)
    
    try:
        path = warping_path(norm_f, norm_s)
        lags = [j - i for (i, j) in path]
        return np.mean(lags)
    except:
        return np.nan


def analyze_persistence():
    print("=== Lag Persistence / Momentum Analysis ===")
    
    # Load aligned data
    df = pl.read_parquet("data/aligned_futures_spot.parquet")
    df = df.sort('timestamp')
    
    timestamps = df['timestamp'].to_numpy()
    fut = df['futures_close'].to_numpy()
    spot = df['spot_close'].to_numpy()
    
    # Parameters
    SHORT_WINDOW = 5  # 5-minute detection window
    LAG_THRESHOLD = 0.5  # Lag > 0.5 bars = "dislocation started" (scaled for short window)
    LOOK_AHEAD = [5, 10, 15, 30]  # minutes to check future
    
    print(f"Short Window: {SHORT_WINDOW} mins")
    print(f"Lag Threshold: {LAG_THRESHOLD} mins")
    print(f"Look Ahead: {LOOK_AHEAD} mins")
    
    # Compute rolling short-window lag at each bar
    print("\nComputing short-window lags...")
    lags = []
    for i in tqdm(range(len(fut))):
        if i < SHORT_WINDOW:
            lags.append(np.nan)
        else:
            lag = compute_short_window_lag(fut[i-SHORT_WINDOW:i], spot[i-SHORT_WINDOW:i], SHORT_WINDOW)
            lags.append(lag)
    
    lags = np.array(lags)
    
    # Find "dislocation start" events
    # Lag crosses threshold from below
    prev_lags = np.roll(lags, 1)
    prev_lags[0] = 0
    
    dislocation_starts = (np.abs(lags) > LAG_THRESHOLD) & (np.abs(prev_lags) <= LAG_THRESHOLD)
    start_indices = np.where(dislocation_starts)[0]
    
    print(f"\nFound {len(start_indices)} dislocation start events")
    
    # For each start event, check what happens in the future
    results = []
    
    for idx in tqdm(start_indices):
        current_lag = lags[idx]
        direction = 1 if current_lag > 0 else -1  # Positive = Futures leads
        
        for horizon in LOOK_AHEAD:
            future_idx = idx + horizon
            if future_idx >= len(lags):
                continue
            
            future_lag = lags[future_idx]
            
            if np.isnan(future_lag):
                continue
            
            # Did lag INCREASE (momentum) or DECREASE (reversion)?
            lag_change = (future_lag - current_lag) * direction
            # Positive lag_change = lag moved in same direction (momentum)
            # Negative lag_change = lag moved opposite (reversion)
            
            # Also check: Is future lag still above threshold?
            still_dislocated = np.abs(future_lag) > LAG_THRESHOLD
            
            results.append({
                'timestamp': timestamps[idx],
                'initial_lag': current_lag,
                'direction': 'FUT_LEADS' if direction > 0 else 'SPOT_LEADS',
                'horizon': horizon,
                'future_lag': future_lag,
                'lag_change': lag_change,
                'still_dislocated': still_dislocated
            })
    
    df_results = pd.DataFrame(results)
    
    if df_results.empty:
        print("No valid results!")
        return
    
    # Analyze by horizon
    print("\n=== RESULTS: What happens AFTER a dislocation starts? ===")
    
    for h in LOOK_AHEAD:
        subset = df_results[df_results['horizon'] == h]
        if len(subset) == 0:
            continue
        
        # Momentum = lag_change > 0 (lag moved further in same direction)
        momentum_pct = (subset['lag_change'] > 0).mean()
        reversion_pct = (subset['lag_change'] < 0).mean()
        still_high_pct = subset['still_dislocated'].mean()
        avg_change = subset['lag_change'].mean()
        
        print(f"\n--- Horizon: {h} minutes ---")
        print(f"  Momentum (lag continues): {momentum_pct:.1%}")
        print(f"  Reversion (lag shrinks): {reversion_pct:.1%}")
        print(f"  Still Dislocated (|lag| > {LAG_THRESHOLD}m): {still_high_pct:.1%}")
        print(f"  Avg Lag Change: {avg_change:.2f} mins")
        
        if momentum_pct > 0.55:
            print(f"  ✅ MOMENTUM SIGNAL DETECTED!")
        elif reversion_pct > 0.55:
            print(f"  ⚠️ Reversion dominant (old strategy would work here)")
        else:
            print(f"  ⊘ No clear edge")
    
    # Breakdown by direction
    print("\n=== By Direction (FUT_LEADS vs SPOT_LEADS) ===")
    for direction in ['FUT_LEADS', 'SPOT_LEADS']:
        subset = df_results[(df_results['horizon'] == 15) & (df_results['direction'] == direction)]
        if len(subset) == 0:
            continue
        momentum_pct = (subset['lag_change'] > 0).mean()
        print(f"  {direction} @ 15m: Momentum = {momentum_pct:.1%}")


if __name__ == '__main__':
    analyze_persistence()
