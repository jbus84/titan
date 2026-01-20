import pandas as pd
import polars as pl
import numpy as np
import glob
import sys
import os

# Add root to Path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.api.features import calculate_features

def run_comparison():
    print("=== FTMO Baseline vs API Feature Engine COMPARISON ===")
    
    # 1. Load Baseline Data
    files = glob.glob('data/ml/features_ohlc/*.parquet')
    if not files:
        print("No feature files found.")
        return
        
    f = files[0]
    print(f"Loading Baseline: {f}")
    df_ftmo = pl.read_parquet(f).to_pandas()
    
    # Ensure sorted by time
    df_ftmo = df_ftmo.sort_values('timestamp').reset_index(drop=True)
    
    # 2. Extract Raw OHLC
    # Assuming columns: timestamp, open, high, low, close
    ohlc_cols = ['timestamp', 'open', 'high', 'low', 'close', 'pair']
    # If pair is missing, add dummy
    if 'pair' not in df_ftmo.columns:
        df_ftmo['pair'] = 'TEST'
        
    df_raw = df_ftmo[ohlc_cols].copy()
    
    # 3. Run API Feature Engine
    print("Running API Feature Calculation...")
    df_api = calculate_features(df_raw)
    
    # 4. Compare Key Features
    valid_features = ['vol_1h', 'roc_4h', 'rsi_14', 'dist_sma50']
    
    # Since rolling windows create NaNs at start, verify start index
    # API might produce NaNs for first 200 bars (SMA200).
    # FTMO baseline might also be NaN or pre-filled.
    
    # Align indices
    # We compare where both represent valid data (e.g. index > 200)
    start_idx = 205
    df_ftmo_slice = df_ftmo.iloc[start_idx:].reset_index(drop=True)
    df_api_slice = df_api.iloc[start_idx:].reset_index(drop=True)
    
    print(f"Comparing {len(df_ftmo_slice)} rows...")
    
    for feat in valid_features:
        if feat not in df_ftmo.columns:
            print(f"Skipping {feat} (Not in Baseline)")
            continue
            
        ftmo_vals = df_ftmo_slice[feat].values
        api_vals = df_api_slice[feat].values
        
        # Handle NaNs in comparison
        # (Both should be NaN or both Value)
        mask = (~np.isnan(ftmo_vals)) & (~np.isnan(api_vals))
        
        if mask.sum() == 0:
            print(f"{feat}: No overlapping valid data.")
            continue
            
        v1 = ftmo_vals[mask]
        v2 = api_vals[mask]
        
        # Metrics
        corr = np.corrcoef(v1, v2)[0, 1]
        diff = np.abs(v1 - v2)
        mean_diff = np.mean(diff)
        max_diff = np.max(diff)
        
        print(f"--- Feature: {feat} ---")
        print(f"  Correlation: {corr:.6f}")
        print(f"  Mean Error:  {mean_diff:.6f}")
        print(f"  Max Error:   {max_diff:.6f}")
        
        if corr < 0.99:
            print(f"  [FAIL] Correlation too low (< 0.99)")
        elif mean_diff > 0.01: 
             print(f"  [WARN] Mean Error > 0.01")
             print(f"    Sample FTMO: {v1[:5]}")
             print(f"    Sample API:  {v2[:5]}")
        else:
             print(f"  [PASS] Matches Baseline.")

if __name__ == "__main__":
    run_comparison()
