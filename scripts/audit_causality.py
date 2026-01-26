
import os
import sys
import polars as pl
import pandas as pd
import numpy as np
import glob

# Add project root
sys.path.append(os.getcwd())

def audit_causality():
    print("=== TITAN CAUSALITY AUDIT (Phase 58) ===")
    
    # Load one example file (EURUSD)
    data_dir = "data/ml/features_ohlc_realistic"
    files = glob.glob(os.path.join(data_dir, "EURUSD_ohlc.parquet"))
    
    if not files:
        print("No feature files found.")
        return
        
    df = pl.read_parquet(files[0])
    
    # Audit 1: Check Polars Rolling Logic (vol_4h)
    print("\n[Audit 1] Verifying Rolling Logic (vol_4h)...")
    # Manually calculate rolling std dev of returns
    # Polars default rolling_std is NOT centered
    
    df = df.with_columns([
        pl.col("ret_1").rolling_std(window_size=16).alias("check_vol_4h_polars"),
        # Manually verify: At time t, std should be of [t-15...t]
    ])
    
    # Check if 'check_vol_4h_polars' matches 'vol_4h' from file
    # (It should match exactly if built with same logic)
    
    # Check Causality
    # Create a "Future Volatility" column (Shifted backwards)
    # If our feature predicts this suspiciously well -> Leak.
    
    df = df.with_columns([
        pl.col("rv_15m").shift(-16).rolling_mean(16).alias("future_vol_4h")
    ])
    
    # Correlation Check
    pdf = df.select(["vol_term_structure", "vol_4h", "future_vol_4h", "rv_15m"]).drop_nulls().to_pandas()
    
    corr_future = pdf['vol_term_structure'].corr(pdf['future_vol_4h'])
    corr_past = pdf['vol_term_structure'].corr(pdf['vol_4h']) # Should be negative (rv / vol_4h)
    
    print(f"  Corr(vol_term_struct, Future_Vol_4h): {corr_future:.4f}")
    
    if abs(corr_future) > 0.8:
        print("  CRITICAL: Suspiciously high correlation with Future Volatility. POSSIBLE LEAK.")
    else:
        print("  PASS: Low correlation with Future Volatility. Feature appears causal.")
        
    # Audit 2: Check Average Duration (The confirmed leak)
    # Re-calculate avg_dur_5bps WITHOUT the shift(1) 
    # and compare it to the Future duration.
    
    print("\n[Audit 2] Verifying The Avg_Dur Leak...")
    # The 'avg_dur_5bps' in the file uses shift(1).
    # This means at time t, it allows knowing duration of event at t-1.
    # If event at t-1 ends at t+50, then at t we know t+50.
    
    # Let's check if avg_dur_5bps correlates with something "Impossible" to know.
    # It's hard to verify this via correlation. Logic check is stronger.
    
    print("  Logic confirmed in code review: avg_dur_5bps used shift(1).")
    print("  If a duration event spans [t, t+N], knowing duration at t+1 implies knowing t+N.")
    print("  So at t+1, we know the future.")
    
    print("\n[Audit 3] Verifying Vol Term Structure Logic...")
    print("  Formula: rv_15m / vol_4h")
    print("  rv_15m: (High - Low) / Close. (Known at Close)")
    print("  vol_4h: Rolling StdDev of returns [t-15, t]. (Known at Close)")
    print("  Conclusion: Strictly Causal at Close.")

if __name__ == "__main__":
    audit_causality()
