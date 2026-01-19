import polars as pl
import numpy as np
import os
import sys

def audit_features(file_path):
    print(f"=== Auditing {os.path.basename(file_path)} ===")
    df = pl.read_parquet(file_path)
    df = df.sort('timestamp')
    
    # 1. Check for Future Leakage in Features
    # Recalculate vol_1h (Std Dev of Returns over 1h)
    # Assuming 15m bars, 1h = 4 bars.
    # Vol usually = std(log_ret) * sqrt(252...)? Or just std(ret)?
    # Let's try simple rolling std of close returns.
    
    df = df.with_columns([
        (pl.col('close') / pl.col('close').shift(1) - 1).alias('manual_ret'),
    ])
    
    # Try multiple windows/types to match "vol_1h"
    # Is it rolling std of returns?
    df = df.with_columns([
        pl.col('manual_ret').rolling_std(window_size=4).alias('calc_vol_1h_ret'),
        pl.col('close').rolling_std(window_size=4).alias('calc_vol_1h_close')
    ])
    
    # Compare
    # Likely log returns standard deviation normalized to something.
    # If we can't match exactly, we check correlation.
    
    print("\n--- Feature Validity Check ---")
    
    # Correlation Check
    corr_vol = df.select(pl.corr('vol_1h', 'calc_vol_1h_ret')).item()
    print(f"Correlation(vol_1h, rolling_std(ret, 4)): {corr_vol:.4f}")
    
    if corr_vol > 0.95:
        print("PASS: vol_1h strongly correlates with rolling trailing volatility.")
    else:
        print("FAIL: vol_1h does not match trailing volatility. Suspicious.")
        
    # 2. Check Suspicious 'future_close' column
    print("\n--- 'future_close' Investigation ---")
    if 'future_close' in df.columns:
        # Check shift
        for i in range(1, 20):
            shifted = df['close'].shift(-i)
            diff = (df['future_close'] - shifted).abs().sum()
            if diff < 1e-9:
                print(f"CRITICAL: 'future_close' is exactly equal to Close shifted by {i} bars.")
                print(f"Index {i} IS THE LEAK.")
                break
        else:
            print("'future_close' calculation unknown. Checking if used in training...")
    
    # 3. Check Target Alignment (Lookahead)
    print("\n--- Target Alignment Check ---")
    # target_max_gain should be max(High[t+1]...High[t+16]) / Close[t]
    # It MUST NOT include High[t].
    
    # Manual Calculation
    df = df.with_columns([
        pl.col('high').shift(-1).rolling_max(window_size=16).shift(-15).alias('manual_fwd_high')
    ])
    # Note: rolling_max(16) on centered? No, Polars rolling is trailing.
    # shifted -1 moves t+1 to t.
    # We want max(t+1..t+16).
    # t+1 column: [h1, h2, h3...]
    # rolling_max(16) at index t+16 gives max(t+1..t+16).
    # So we shift result back by 15? or 16? 
    # Let's simple check:
    # manual_target = (manual_fwd_high - close) / close * 10000
    
    df = df.with_columns([
        ((pl.col('manual_fwd_high') - pl.col('close')) / pl.col('close') * 10000).alias('manual_target')
    ])
    
    # Compare with 'target_max_gain'
    diff_target = (df['target_max_gain'] - df['manual_target']).abs().mean()
    print(f"Mean Abs Diff (Target vs Manual): {diff_target:.4f} bps")
    
    if diff_target < 1.0:
        print("PASS: Target calculation confirmed as Forward(1..16).")
    else:
        print("FAIL: Target calculation mismatch. Possible inclusion of current bar (Lookahead).")
        
    # 4. Check RSI (Standard Indicator)
    # RSI 14
    # We won't reimplement RSI exactly due to smoothing variations, but we check if it knows the future.
    # If RSI[t] correlates with Return[t+1], it leaks.
    
    corr_leak = df.select(pl.corr('rsi_14', 'fwd_ret')).item()
    print(f"Correlation(RSI_14, Future_Return): {corr_leak:.4f}")
    if abs(corr_leak) > 0.5:
         print("WARNING: Indicator highly correlated with future. Possible leakage?")
    else:
         print("PASS: No obvious linear leakage in RSI.")

if __name__ == "__main__":
    import glob
    files = glob.glob('data/ml/features_ohlc/*USD_ohlc.parquet')
    if files:
        audit_features(files[0])
    else:
        print("No files found.")
