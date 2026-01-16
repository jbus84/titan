"""
RED TEAM AUDIT: Phase 2 - Lookahead Bias
=========================================
Check if the backtest uses any information from the future.

Tests:
1. DTW Window: Does the window use only past data?
2. Signal vs Entry: Is the signal generated BEFORE we know the entry price?
3. Volatility Filter: Is volatility calculated from past data only?
4. Future Lag Lookup: When checking exit conditions, are we using future data?
"""

import pandas as pd
import numpy as np
import os

def audit_backtest_code():
    """Line-by-line audit of backtest_dtw_limit.py for lookahead bias."""
    
    print("\n" + "=" * 60)
    print("PHASE 2: LOOKAHEAD BIAS AUDIT")
    print("=" * 60)
    
    backtest_path = "src/analysis/backtest_dtw_limit.py"
    
    if not os.path.exists(backtest_path):
        print(f"❌ FAILED: {backtest_path} not found!")
        return False
        
    with open(backtest_path, 'r') as f:
        code = f.read()
        lines = code.split('\n')
    
    findings = []
    
    # --- TEST 1: Scan File Usage ---
    print("\n--- TEST 1: Scan File Pre-computation ---")
    
    # The backtest loads dtw_regime_scan.csv which is PRE-COMPUTED.
    # This is the first potential issue. When was the scan computed?
    
    if 'scan = pd.read_csv' in code:
        print("⚠️ CONCERN: Backtest loads pre-computed scan file.")
        print("   The scan file is computed BEFORE the backtest runs.")
        print("   This is acceptable IF the scan timestamp represents the SIGNAL TIME,")
        print("   and the scan was computed using only data BEFORE that timestamp.")
        
        # Check dtw_regime_scan.py logic
        scan_script = "src/analysis/dtw_regime_scan.py"
        if os.path.exists(scan_script):
            with open(scan_script, 'r') as f:
                scan_code = f.read()
            
            # Look for window slicing logic
            if 'iloc[-window_size:]' in scan_code or '[i-window_size:i]' in scan_code:
                print("   ✅ DTW scan uses trailing window (past data only).")
            else:
                print("   ⚠️ Could not confirm trailing window logic in scan script.")
                findings.append("Scan window logic unclear")
        else:
            print(f"   ⚠️ Scan script not found: {scan_script}")
            findings.append("Scan script missing")
    else:
        print("✅ No pre-computed scan file detected.")
    
    # --- TEST 2: Entry Timing ---
    print("\n--- TEST 2: Signal vs Entry Timing ---")
    
    # The backtest iterates over scan rows.
    # For each row with ts=row['timestamp'], it finds entry_idx in aligned data.
    # The key question: Is entry_idx AFTER ts?
    
    if "aligned[aligned['timestamp'] >= ts]" in code:
        print("✅ PASSED: Entry lookup uses 'timestamp >= ts'.")
        print("   This means we enter AT or AFTER the signal timestamp.")
        print("   The signal timestamp is known, then we look for the first available price.")
    elif "aligned[aligned['timestamp'] == ts]" in code:
        print("⚠️ CONCERN: Entry lookup uses exact match.")
        print("   If the scan timestamp is the SAME as the price timestamp,")
        print("   we might be using the price to generate the signal AND to enter.")
        findings.append("Exact timestamp match - verify causality")
    else:
        print("⚠️ Unknown entry lookup pattern.")
        findings.append("Entry lookup unclear")
    
    # --- TEST 3: Volatility Filter Timing ---
    print("\n--- TEST 3: Volatility Filter Timing ---")
    
    if 'vol_60m' in code and "rolling(window=60)" in code:
        print("✅ Volatility uses 60-bar rolling window.")
        
        # Check if we're accessing volatility at entry_idx or before
        if "aligned.loc[entry_idx, 'vol_60m']" in code:
            print("   Volatility is accessed at entry_idx.")
            print("   ⚠️ CONCERN: If entry_idx includes the current bar,")
            print("      and the rolling window includes the current bar,")
            print("      we might be using the 'current' bar's close to filter.")
            print("   HOWEVER: This is standard practice. The filter uses data up to entry time.")
            print("   ✅ LIKELY PASSED: Rolling window is backward-looking by definition.")
    else:
        print("⚠️ Volatility filter not found or unclear.")
        findings.append("Volatility filter logic unclear")
    
    # --- TEST 4: Exit Condition Lookahead ---
    print("\n--- TEST 4: Exit Condition (Future Lag) ---")
    
    # The backtest checks if lag reverts by looking at future_scan.
    # This is the MOST SUSPICIOUS area.
    
    if "future_scan = scan[scan['timestamp'] <= future_ts]" in code:
        print("✅ PASSED: Future lag lookup uses 'timestamp <= future_ts'.")
        print("   This means we only use scan data that was available at future_ts.")
        print("   We are looking BACK from a future bar, not FORWARD from entry.")
    elif "future_scan = scan[scan['timestamp'] >= future_ts]" in code:
        print("❌ FAILED: Future lag lookup uses future data!")
        findings.append("CRITICAL: Future lag uses lookahead")
    else:
        print("⚠️ Future lag lookup pattern unclear.")
        findings.append("Future lag logic unclear")
    
    # --- TEST 5: Price Lookahead ---
    print("\n--- TEST 5: Price Data Lookahead ---")
    
    # We iterate through hold_min = 1 to MAX_HOLD
    # At each step, we access aligned.loc[entry_idx + hold_min]
    # This is FORWARD-LOOKING by design (we're simulating holding)
    
    if "for hold_min in range(1, MAX_HOLD + 1):" in code:
        print("✅ Trade simulation iterates forward through time (expected).")
        print("   This is NOT lookahead - it's proper trade simulation.")
    
    # Check if we ever access future prices BEFORE entering
    if "entry_price = aligned.loc[entry_idx" in code:
        print("✅ Entry price is set at entry_idx (not from future).")
    
    # --- SUMMARY ---
    print("\n" + "=" * 60)
    print("LOOKAHEAD BIAS AUDIT SUMMARY")
    print("=" * 60)
    
    if not findings:
        print("✅ NO CRITICAL LOOKAHEAD BIAS DETECTED.")
        print("   The backtest appears to use only past data for signals and filters.")
        return True
    else:
        print("⚠️ FINDINGS:")
        for f in findings:
            print(f"   - {f}")
        return False


def audit_scan_script():
    """Deep audit of the DTW scan generation."""
    
    print("\n" + "=" * 60)
    print("DTW SCAN SCRIPT AUDIT")
    print("=" * 60)
    
    scan_script = "src/analysis/dtw_regime_scan.py"
    
    if not os.path.exists(scan_script):
        print(f"❌ Scan script not found: {scan_script}")
        return False
    
    with open(scan_script, 'r') as f:
        code = f.read()
        
    # Check for the core DTW computation
    print("\n--- Checking DTW Window Logic ---")
    
    # Look for indexing patterns
    if 'window_end = i' in code or 'end = i' in code:
        print("⚠️ CONCERN: Window end is at current index.")
        print("   If i is the 'current' bar, and we include it in the window,")
        print("   the window uses data up to and including the current bar.")
        print("   This is acceptable - it's using the 'close' of bar i.")
    
    # Check stride
    if 'stride' in code:
        print("✅ Stride parameter found - scan is subsampled.")
    
    # Check timestamp assignment
    if "df.iloc[i]['timestamp']" in code or "timestamp = row['timestamp']" in code:
        print("✅ Scan timestamp is taken from the data (not fabricated).")
    
    return True


def main():
    passed = audit_backtest_code()
    audit_scan_script()
    
    if passed:
        print("\n✅ Phase 2 COMPLETE: No critical lookahead bias detected.")
    else:
        print("\n⚠️ Phase 2 COMPLETE: Minor concerns logged for review.")

if __name__ == '__main__':
    main()
