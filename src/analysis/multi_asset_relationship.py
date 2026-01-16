"""
Multi-Asset CME-Spot Relationship Analysis
==========================================
Compare lead-lag relationships across Gold, EURUSD, and USDJPY
to identify which (if any) markets have exploitable signals.
"""

import pandas as pd
import numpy as np
import polars as pl
from scipy import stats

def analyze_asset(path, name):
    print(f"\n{'='*60}")
    print(f"ANALYZING: {name}")
    print(f"{'='*60}")
    
    try:
        df = pl.read_parquet(path).sort('timestamp').to_pandas()
    except Exception as e:
        print(f"  Error loading: {e}")
        return None
    
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.set_index('timestamp')
    
    print(f"  Rows: {len(df)}")
    
    # Returns
    df['fut_ret'] = df['futures_close'].pct_change()
    df['spot_ret'] = df['spot_close'].pct_change()
    
    # Basic stats
    ret_corr = df['fut_ret'].corr(df['spot_ret'])
    print(f"\n  Return Correlation (contemporaneous): {ret_corr:.4f}")
    
    # Lead-lag at key points
    fut_ret = df['fut_ret'].dropna().values
    spot_ret = df['spot_ret'].dropna().values
    
    lags_to_check = [0, 1, 2, 5, 10]
    print(f"\n  Cross-Correlations (Fut leads Spot):")
    
    best_lag = 0
    best_corr = 0
    
    for lag in lags_to_check:
        if lag == 0:
            corr = np.corrcoef(fut_ret, spot_ret)[0, 1]
        else:
            corr = np.corrcoef(fut_ret[:-lag], spot_ret[lag:])[0, 1]
        print(f"    Lag {lag:2d}m: {corr:.4f}")
        if abs(corr) > abs(best_corr):
            best_corr = corr
            best_lag = lag
    
    print(f"\n  Best Lag: {best_lag}m with corr {best_corr:.4f}")
    
    # Regression significance test
    p_value = 1.0
    r_squared = 0.0
    
    if len(fut_ret) > 100:
        # Test lag 1
        X = fut_ret[:-1]
        y = spot_ret[1:]
        slope, intercept, r_value, p_value, std_err = stats.linregress(X, y)
        r_squared = r_value**2
        sig = 'SIG' if p_value < 0.05 else 'NS'
        print(f"\n  Predictability (lag 1m): R²={r_squared:.6f}, p={p_value:.4f} [{sig}]")
        
        if p_value < 0.05:
            print(f"  ✅ POTENTIAL SIGNAL: Futures may predict Spot!")
        else:
            print(f"  ❌ No significant predictive power")
    
    return {
        'Asset': name, 
        'Ret Corr': f"{ret_corr:.4f}", 
        'Best Lag': best_lag, 
        'Best Corr': f"{best_corr:.4f}",
        'Pred R²': f"{r_squared:.6f}",
        'Pred p': f"{p_value:.4f}",
        'Signal?': '✅' if p_value < 0.05 else '❌'
    }


def main():
    print("="*60)
    print("MULTI-ASSET CME-SPOT RELATIONSHIP ANALYSIS")
    print("="*60)
    
    # All available assets
    assets = [
        ('data/aligned_futures_spot.parquet', 'GOLD'),
        ('data/aligned_eurusd.parquet', 'EURUSD'),
        ('data/aligned_usdjpy.parquet', 'USDJPY'),
    ]
    
    results = []
    for path, name in assets:
        r = analyze_asset(path, name)
        if r:
            results.append(r)
    
    # Summary
    print(f"\n{'='*60}")
    print('SUMMARY: WHICH ASSETS SHOW A SIGNAL?')
    print(f"{'='*60}")
    print(pd.DataFrame(results).to_string(index=False))
    
    # Verdict
    has_signal = any(r['Signal?'] == '✅' for r in results)
    
    print(f"\n{'='*60}")
    if has_signal:
        print("✅ AT LEAST ONE ASSET SHOWS POTENTIAL SIGNAL")
    else:
        print("❌ NO ASSETS SHOW SIGNIFICANT LEAD-LAG SIGNAL")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
