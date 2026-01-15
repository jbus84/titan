import pandas as pd
import numpy as np
import sys
import os

def verify_stats():
    print('=== DTW Lag Reversion Probability Verification ===')
    
    scan_path = "data/dtw_regime_scan.csv"
    if not os.path.exists(scan_path):
        print("Scan file not found.")
        return
        
    df = pd.read_csv(scan_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp')
    
    # Define "Signal" as Lag > 5m
    THRESHOLD = 5.0
    TARGET = 1.0
    
    # Function to check reversion
    # Since scan is subsampled (stride=30 usually?), we need to be careful.
    # Actually dtw_regime_scan output usually has one row per window step.
    # Let's check stride.
    time_diff = df['timestamp'].diff().median()
    print(f"Data Stride: {time_diff}")
    
    # We want to know: Given |Lag| > 5, does it touch |Lag| < 1 within X minutes?
    
    signals = df[df['avg_lag'].abs() > THRESHOLD].index
    
    horizons = [15, 30, 60, 120] # minutes
    stats = {}
    
    for h in horizons:
        reverted_count = 0
        total_signals = 0
        
        # This loop is slow if naive.
        # Vectorized approach:
        # For each horizon, we look ahead.
        # But lag is a time series.
        
        # Let's simple loop. It's robust.
        valid_signals = []
        for idx in signals:
            current_time = df.loc[idx, 'timestamp']
            cutoff_time = current_time + pd.Timedelta(minutes=h)
            
            # Slice future
            future = df.loc[idx+1:]
            future = future[future['timestamp'] <= cutoff_time]
            
            if future.empty: continue
            
            total_signals += 1
            
            # Check if ANY point in future has |Lag| < 1
            if (future['avg_lag'].abs() < TARGET).any():
                reverted_count += 1
                
        pct = reverted_count / total_signals if total_signals > 0 else 0
        stats[h] = pct
        print(f"Horizon {h}m: {reverted_count}/{total_signals} Reverted ({pct:.1%})")
        
    print("\n--- Conclusion ---")
    print("Does 85% hold true?")

if __name__ == '__main__':
    verify_stats()
