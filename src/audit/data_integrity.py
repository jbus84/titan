"""
RED TEAM AUDIT: Phase 1 - Data Integrity
=========================================
Systematically verify the quality and consistency of the aligned data files.

Tests:
1. Timestamp Alignment: Are Futures and Spot truly synchronized?
2. Timezone Verification: Is everything in UTC?
3. Data Gaps: Are there missing bars?
4. Price Field Consistency: Are we comparing apples to apples?
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime

def audit_aligned_file(path, name):
    print(f"\n{'='*60}")
    print(f"AUDITING: {name}")
    print(f"File: {path}")
    print(f"{'='*60}")
    
    if not os.path.exists(path):
        print(f"❌ FAILED: File not found!")
        return False
        
    df = pd.read_parquet(path)
    
    # --- TEST 1: Timestamp Alignment ---
    print("\n--- TEST 1: Timestamp Alignment ---")
    
    # Check if timestamp column exists and is datetime
    if 'timestamp' not in df.columns:
        print("❌ FAILED: No 'timestamp' column found!")
        return False
        
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Check for duplicates
    dup_count = df['timestamp'].duplicated().sum()
    if dup_count > 0:
        print(f"⚠️ CONCERN: {dup_count} duplicate timestamps found!")
    else:
        print("✅ PASSED: No duplicate timestamps.")
    
    # Check monotonicity
    is_sorted = df['timestamp'].is_monotonic_increasing
    if not is_sorted:
        print("❌ FAILED: Timestamps are NOT monotonically increasing!")
        return False
    else:
        print("✅ PASSED: Timestamps are sorted.")
    
    # --- TEST 2: Timezone Verification ---
    print("\n--- TEST 2: Timezone Verification ---")
    
    first_ts = df['timestamp'].iloc[0]
    last_ts = df['timestamp'].iloc[-1]
    
    # Check if timezone-aware
    if first_ts.tzinfo is None:
        print("⚠️ CONCERN: Timestamps are timezone-naive. Assuming UTC.")
    else:
        print(f"✅ Timezone: {first_ts.tzinfo}")
        
    print(f"   First: {first_ts}")
    print(f"   Last: {last_ts}")
    print(f"   Range: {(last_ts - first_ts).days} days")
    
    # Check for DST anomalies (23 or 25 hour days in March/November)
    # This is a heuristic - look for unexpected gaps
    df['hour'] = df['timestamp'].dt.hour
    hour_counts = df['hour'].value_counts().sort_index()
    min_hour_count = hour_counts.min()
    max_hour_count = hour_counts.max()
    imbalance = max_hour_count / min_hour_count if min_hour_count > 0 else float('inf')
    
    if imbalance > 1.5:
        print(f"⚠️ CONCERN: Hour distribution imbalance ({imbalance:.2f}x). Possible DST or data gaps.")
        print(f"   Min hour count: {min_hour_count}, Max: {max_hour_count}")
    else:
        print(f"✅ PASSED: Hour distribution is balanced (imbalance: {imbalance:.2f}x).")
    
    # --- TEST 3: Data Gaps ---
    print("\n--- TEST 3: Data Gaps ---")
    
    df['time_diff'] = df['timestamp'].diff()
    expected_freq = pd.Timedelta(minutes=1)  # Assuming 1-minute data
    
    # Find gaps > 1 minute
    large_gaps = df[df['time_diff'] > expected_freq * 2]
    gap_count = len(large_gaps)
    
    if gap_count > 0:
        print(f"⚠️ CONCERN: {gap_count} gaps > 2 minutes found.")
        # Show top 5 largest gaps
        top_gaps = large_gaps.nlargest(5, 'time_diff')[['timestamp', 'time_diff']]
        print("   Top 5 gaps:")
        for _, row in top_gaps.iterrows():
            print(f"      {row['timestamp']}: {row['time_diff']}")
            
        # Check if gaps are weekends (expected)
        weekend_gaps = large_gaps[large_gaps['timestamp'].dt.dayofweek.isin([0, 5, 6])]
        non_weekend_gaps = gap_count - len(weekend_gaps)
        if non_weekend_gaps > 0:
            print(f"   ⚠️ {non_weekend_gaps} gaps are NOT on weekends!")
        else:
            print(f"   ✅ All gaps appear to be weekends/holidays.")
    else:
        print("✅ PASSED: No unexpected gaps.")
    
    # --- TEST 4: Price Field Consistency ---
    print("\n--- TEST 4: Price Field Consistency ---")
    
    required_cols = ['spot_close', 'futures_close']
    missing_cols = [c for c in required_cols if c not in df.columns]
    
    if missing_cols:
        print(f"❌ FAILED: Missing columns: {missing_cols}")
        # Check what columns exist
        print(f"   Available columns: {df.columns.tolist()}")
        return False
    else:
        print("✅ PASSED: Required columns exist.")
    
    # Check for NaN values
    nan_spot = df['spot_close'].isna().sum()
    nan_futures = df['futures_close'].isna().sum()
    
    if nan_spot > 0 or nan_futures > 0:
        print(f"⚠️ CONCERN: NaN values found. Spot: {nan_spot}, Futures: {nan_futures}")
    else:
        print("✅ PASSED: No NaN values in price columns.")
    
    # Check for zero or negative prices
    zero_spot = (df['spot_close'] <= 0).sum()
    zero_futures = (df['futures_close'] <= 0).sum()
    
    if zero_spot > 0 or zero_futures > 0:
        print(f"❌ FAILED: Zero/negative prices! Spot: {zero_spot}, Futures: {zero_futures}")
        return False
    else:
        print("✅ PASSED: All prices are positive.")
    
    # Check price reasonableness (basic sanity)
    spot_mean = df['spot_close'].mean()
    futures_mean = df['futures_close'].mean()
    basis = (futures_mean / spot_mean - 1) * 10000  # bps
    
    print(f"   Spot Mean: {spot_mean:.4f}")
    print(f"   Futures Mean: {futures_mean:.4f}")
    print(f"   Avg Basis: {basis:.2f} bps")
    
    if abs(basis) > 100:  # More than 1% difference
        print(f"⚠️ CONCERN: Large basis ({basis:.2f} bps). Could indicate misalignment.")
    else:
        print("✅ Basis is within expected range.")
    
    # --- TEST 5: Alignment Verification (Critical) ---
    print("\n--- TEST 5: Spot-Futures Alignment Check ---")
    
    # Calculate correlation
    corr = df['spot_close'].corr(df['futures_close'])
    print(f"   Correlation: {corr:.4f}")
    
    if corr < 0.99:
        print(f"⚠️ CONCERN: Correlation < 0.99. Possible misalignment.")
    else:
        print("✅ PASSED: High correlation suggests proper alignment.")
    
    # Calculate lead-lag at the raw data level
    # Shift futures back by 1 bar and compare correlation
    corr_lag1 = df['spot_close'].corr(df['futures_close'].shift(1))
    corr_lead1 = df['spot_close'].corr(df['futures_close'].shift(-1))
    
    print(f"   Corr (Futures Lag 1): {corr_lag1:.4f}")
    print(f"   Corr (Futures Lead 1): {corr_lead1:.4f}")
    
    if corr_lead1 > corr and corr_lead1 > corr_lag1:
        print("   ⚠️ CONCERN: Futures appears to LEAD spot in raw data. Possible timestamp issue.")
    elif corr_lag1 > corr:
        print("   ⚠️ CONCERN: Futures LAGS spot in raw data. Unexpected for this strategy.")
    else:
        print("   ✅ Correlation structure is as expected.")
    
    return True


def main():
    print("=" * 60)
    print("RED TEAM AUDIT: Phase 1 - Data Integrity")
    print("=" * 60)
    
    # Define all aligned files to audit
    files_to_audit = [
        ("data/aligned_futures_spot.parquet", "Gold"),
        ("data/aligned_eurusd.parquet", "EURUSD"),
        ("data/aligned_usdjpy.parquet", "USDJPY"),
    ]
    
    results = {}
    
    for path, name in files_to_audit:
        results[name] = audit_aligned_file(path, name)
    
    # Summary
    print("\n" + "=" * 60)
    print("AUDIT SUMMARY")
    print("=" * 60)
    
    for name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"   {name}: {status}")
    
    all_passed = all(results.values())
    
    if all_passed:
        print("\n✅ Phase 1 COMPLETE: All data integrity checks passed.")
    else:
        print("\n❌ Phase 1 FAILED: Critical issues found. DO NOT PROCEED.")

if __name__ == '__main__':
    main()
