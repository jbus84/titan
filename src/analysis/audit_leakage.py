
import polars as pl
import pandas as pd
import numpy as np
import os
from datetime import timedelta

def check_leakage():
    print("=== Data Leakage Audit ===")
    
    # 1. Load Signals (Generated Features)
    sig_path = 'src/ftmo/signals_2025.parquet'
    if not os.path.exists(sig_path):
        print("Signal file not found.")
        return

    df = pl.read_parquet(sig_path)
    print(f"Loaded {len(df)} signals.")
    
    # 2. Check Timestamp Alignment
    # Hypothesis: If timestamp is 10:00, feature 'vol_1h' should use data from 09:00-10:00.
    # If it uses 10:00-11:00, that's leakage.
    
    # We need Raw Tick Data or 1min OHLC to verify.
    # Let's load a sample 1min file (e.g. EURUSD_futures_v2.parquet or aligned)
    # Try aligned first as it's the base for backtests.
    
    pairs = df['pair'].unique().to_list()
    if 'EURUSD' in pairs:
        pair = 'EURUSD'
        # Search for data file
        aligned_path = 'data/15m/EURUSD_15m.parquet'
        
        if not os.path.exists(aligned_path):
            print(f"Ref data {aligned_path} not found.")
            return

        print(f"Auditing {pair} against {aligned_path}...")
        ref_df = pl.read_parquet(aligned_path).sort('timestamp')
        
        # Join on timestamp
        test_df = df.filter(pl.col('pair') == pair).sort('timestamp')
        
        # Pick a sample row (Mid-sample)
        idx = 100
        if idx >= len(test_df): idx = 0
        row = test_df.row(idx, named=True)
        ts = row['timestamp']
        vol_feature = row['vol_1h']
        
        print(f"\nChecking Signal at {ts}...")
        print(f"Feature vol_1h = {vol_feature}")
        
        # Calculate Vol from 15m Data (Looking BACK 1 hour = 4 bars)
        # 1h Vol usually = std(15m returns) * sqrt(4)? Or just std?
        # Let's check the raw values.
        
        # Backward Slice: [TS - 1h, TS) -> e.g. 09:00, 09:15, 09:30, 09:45
        start_ts = ts - timedelta(hours=1)
        raw_slice = ref_df.filter((pl.col('timestamp') >= start_ts) & (pl.col('timestamp') < ts))
        
        print(f"Backward Slice: {len(raw_slice)} bars")
        if len(raw_slice) > 0:
            closes = raw_slice['close'].to_numpy() # 15m parquet has 'close'
            returns = np.diff(closes) / closes[:-1]
            try:
                calc_vol = np.std(returns)
                print(f"Calculated Vol (Backward Raw): {calc_vol}")
                print(f"Calculated Vol (Backward BPS): {calc_vol * 10000:.2f} bps")
                if abs(calc_vol * 10000 - vol_feature) < 5.0:
                    print(f"MATCH: Feature ({vol_feature:.2f}) matches Backward Vol ({calc_vol*10000:.2f})")
                else:
                    print(f"MISMATCH: Feature ({vol_feature:.2f}) != Backward Vol ({calc_vol*10000:.2f})")
            except: pass
            
        # Forward Slice: [TS, TS + 1h) -> e.g. 10:00, 10:15, 10:30, 10:45
        end_ts = ts + timedelta(hours=1)
        fwd_slice = ref_df.filter((pl.col('timestamp') >= ts) & (pl.col('timestamp') < end_ts))
        
        print(f"Forward Slice: {len(fwd_slice)} bars")
        if len(fwd_slice) > 0:
            closes = fwd_slice['close'].to_numpy()
            returns = np.diff(closes) / closes[:-1]
            try:
                fwd_vol = np.std(returns)
                print(f"Calculated Vol (Forward - LEAKAGE BPS): {fwd_vol * 10000:.2f} bps")
                if abs(fwd_vol * 10000 - vol_feature) < 5.0:
                     print("CRITICAL FAIL: Feature matches FORWARD volatility!")
            except: pass
            
    print("Audit Complete.")

if __name__ == "__main__":
    check_leakage()
