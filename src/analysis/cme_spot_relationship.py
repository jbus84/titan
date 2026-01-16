"""
CME Futures vs Spot: Fundamental Relationship Analysis
========================================================
Back to basics. Before trading anything, understand:
1. Is there a relationship between CME futures and spot?
2. Who leads whom?
3. At what timeframe?
"""

import pandas as pd
import numpy as np
import polars as pl
from scipy import stats
from scipy.signal import correlate
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare(path):
    """Load aligned data and prepare for analysis."""
    df = pl.read_parquet(path)
    df = df.sort('timestamp')
    
    # Convert to pandas for convenience
    pdf = df.to_pandas()
    pdf['timestamp'] = pd.to_datetime(pdf['timestamp'])
    pdf = pdf.set_index('timestamp')
    
    return pdf


def analyze_basic_stats(df, name):
    """Basic statistics about the relationship."""
    print(f"\n{'='*60}")
    print(f"BASIC STATISTICS: {name}")
    print(f"{'='*60}")
    
    # Correlation
    corr = df['futures_close'].corr(df['spot_close'])
    print(f"\nPrice Correlation: {corr:.6f}")
    
    # Calculate returns
    df['fut_ret'] = df['futures_close'].pct_change()
    df['spot_ret'] = df['spot_close'].pct_change()
    
    ret_corr = df['fut_ret'].corr(df['spot_ret'])
    print(f"Return Correlation: {ret_corr:.4f}")
    
    # Spread statistics
    df['spread'] = df['futures_close'] - df['spot_close']
    df['spread_pct'] = (df['spread'] / df['spot_close']) * 10000  # in bps
    
    print(f"\nSpread (Futures - Spot):")
    print(f"  Mean: {df['spread_pct'].mean():.2f} bps")
    print(f"  Std: {df['spread_pct'].std():.2f} bps")
    print(f"  Min: {df['spread_pct'].min():.2f} bps")
    print(f"  Max: {df['spread_pct'].max():.2f} bps")
    
    return df


def analyze_lead_lag(df, name, max_lag=60):
    """Cross-correlation analysis to determine lead-lag."""
    print(f"\n{'='*60}")
    print(f"LEAD-LAG ANALYSIS: {name}")
    print(f"{'='*60}")
    
    # Use returns for stationarity
    fut_ret = df['fut_ret'].dropna().values
    spot_ret = df['spot_ret'].dropna().values
    
    # Cross-correlation at various lags
    lags = range(-max_lag, max_lag + 1)
    correlations = []
    
    for lag in lags:
        if lag < 0:
            # Negative lag: spot leads (spot earlier)
            corr = np.corrcoef(spot_ret[:lag], fut_ret[-lag:])[0, 1]
        elif lag > 0:
            # Positive lag: futures leads (futures earlier)
            corr = np.corrcoef(fut_ret[:-lag], spot_ret[lag:])[0, 1]
        else:
            corr = np.corrcoef(fut_ret, spot_ret)[0, 1]
        correlations.append(corr)
    
    correlations = np.array(correlations)
    
    # Find peak
    peak_idx = np.argmax(np.abs(correlations))
    peak_lag = list(lags)[peak_idx]
    peak_corr = correlations[peak_idx]
    
    print(f"\nCross-Correlation Analysis (max_lag={max_lag} mins):")
    print(f"  Peak Correlation: {peak_corr:.4f}")
    print(f"  At Lag: {peak_lag} minutes")
    
    if peak_lag > 0:
        print(f"  ➡️ FUTURES LEADS by {peak_lag} minutes")
    elif peak_lag < 0:
        print(f"  ➡️ SPOT LEADS by {-peak_lag} minutes")
    else:
        print(f"  ⚖️ NO CLEAR LEAD (Contemporaneous)")
    
    # Show correlations at specific lags
    print(f"\nCorrelations at key lags:")
    for check_lag in [-10, -5, -2, -1, 0, 1, 2, 5, 10]:
        if -max_lag <= check_lag <= max_lag:
            idx = list(lags).index(check_lag)
            print(f"  Lag {check_lag:+3d}m: {correlations[idx]:.4f}")
    
    return peak_lag, peak_corr


def analyze_granger_causality(df, name, max_lag=5):
    """Simplified Granger causality test using regression."""
    print(f"\n{'='*60}")
    print(f"GRANGER CAUSALITY (Simplified): {name}")
    print(f"{'='*60}")
    
    # Test: Does lagged futures predict spot returns beyond what lagged spot predicts?
    # Simplified: Just check if adding lagged fut improves R² over lagged spot alone
    
    print("\nQuestion: Does LAGGED Futures Return help predict CURRENT Spot Return?")
    
    # Prepare data
    data = df[['fut_ret', 'spot_ret']].dropna().copy()
    
    for lag in range(1, max_lag + 1):
        data[f'fut_lag{lag}'] = data['fut_ret'].shift(lag)
        data[f'spot_lag{lag}'] = data['spot_ret'].shift(lag)
    
    data = data.dropna()
    
    y = data['spot_ret'].values
    
    # Model 1: spot_ret ~ spot_lag1 (baseline)
    X1 = data['spot_lag1'].values.reshape(-1, 1)
    from numpy.linalg import lstsq
    
    # Simple R² calculation
    def calc_r2(X, y):
        X_with_const = np.column_stack([np.ones(len(X)), X])
        coef, residuals, rank, s = lstsq(X_with_const, y, rcond=None)
        y_pred = X_with_const @ coef
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        return 1 - ss_res / ss_tot
    
    r2_baseline = calc_r2(X1, y)
    
    # Model 2: spot_ret ~ spot_lag1 + fut_lag1
    X2 = np.column_stack([data['spot_lag1'].values, data['fut_lag1'].values])
    r2_with_fut = calc_r2(X2, y)
    
    improvement = r2_with_fut - r2_baseline
    
    print(f"\n  Baseline R² (spot_lag1 only): {r2_baseline:.6f}")
    print(f"  R² with fut_lag1 added: {r2_with_fut:.6f}")
    print(f"  Improvement: {improvement:.6f}")
    
    if improvement > 0.0001:  # Meaningful improvement threshold
        print(f"  ✅ Futures DOES add predictive power")
    else:
        print(f"  ❌ Futures does NOT add meaningful predictive power")
    
    # Reverse test: Does lagged spot predict futures?
    print("\n  (Reverse test: Does lagged spot predict futures?)")
    y_fut = data['fut_ret'].values
    X_fut_base = data['fut_lag1'].values.reshape(-1, 1)
    X_fut_with_spot = np.column_stack([data['fut_lag1'].values, data['spot_lag1'].values])
    
    r2_fut_base = calc_r2(X_fut_base, y_fut)
    r2_fut_with_spot = calc_r2(X_fut_with_spot, y_fut)
    improvement_reverse = r2_fut_with_spot - r2_fut_base
    
    print(f"  Improvement from adding spot_lag1: {improvement_reverse:.6f}")


def analyze_at_different_timeframes(df, name):
    """Analyze relationship at different bar sizes."""
    print(f"\n{'='*60}")
    print(f"TIMEFRAME ANALYSIS: {name}")
    print(f"{'='*60}")
    
    timeframes = ['5min', '15min', '30min', '60min']
    
    results = []
    
    for tf in timeframes:
        # Resample
        df_resampled = df.resample(tf).agg({
            'futures_close': 'last',
            'spot_close': 'last'
        }).dropna()
        
        # Calculate returns
        df_resampled['fut_ret'] = df_resampled['futures_close'].pct_change()
        df_resampled['spot_ret'] = df_resampled['spot_close'].pct_change()
        
        # Correlation
        ret_corr = df_resampled['fut_ret'].corr(df_resampled['spot_ret'])
        
        # Lead-lag (1 bar)
        corr_fut_leads = df_resampled['fut_ret'].shift(1).corr(df_resampled['spot_ret'])
        corr_spot_leads = df_resampled['spot_ret'].shift(1).corr(df_resampled['fut_ret'])
        
        results.append({
            'Timeframe': tf,
            'Bars': len(df_resampled),
            'Contemporaneous': f"{ret_corr:.4f}",
            'Fut Leads (1 bar)': f"{corr_fut_leads:.4f}",
            'Spot Leads (1 bar)': f"{corr_spot_leads:.4f}"
        })
    
    print(pd.DataFrame(results).to_string(index=False))
    
    print("\n--- INTERPRETATION ---")
    print("If 'Fut Leads (1 bar)' > 0: Futures move PREDICTS Spot move")
    print("If 'Spot Leads (1 bar)' > 0: Spot move PREDICTS Futures move")


def analyze_predictability(df, name):
    """Can lagged futures predict spot returns?"""
    print(f"\n{'='*60}")
    print(f"PREDICTABILITY TEST: {name}")
    print(f"{'='*60}")
    
    # Create lagged features
    for lag in [1, 2, 3, 5, 10]:
        df[f'fut_ret_lag{lag}'] = df['fut_ret'].shift(lag)
    
    # Simple regression: spot_ret ~ fut_ret_lag1
    from scipy import stats
    
    print("\nRegression: spot_ret ~ fut_ret_lag(X)")
    print("(Can lagged futures returns predict spot returns?)\n")
    
    for lag in [1, 2, 3, 5, 10]:
        X = df[f'fut_ret_lag{lag}'].dropna()
        y = df.loc[X.index, 'spot_ret']
        
        # Filter to common non-null
        mask = ~(X.isna() | y.isna())
        X = X[mask].values
        y = y[mask].values
        
        slope, intercept, r_value, p_value, std_err = stats.linregress(X, y)
        
        sig = "✅ SIG" if p_value < 0.05 else "❌ NS"
        print(f"  Lag {lag:2d}m: β={slope:+.6f}, R²={r_value**2:.6f}, p={p_value:.4f} {sig}")


def main():
    print("=" * 60)
    print("CME FUTURES vs SPOT: FUNDAMENTAL RELATIONSHIP ANALYSIS")
    print("Asset: EURUSD")
    print("=" * 60)
    
    # Load data
    df = load_and_prepare("data/aligned_eurusd.parquet")
    print(f"\nLoaded {len(df)} rows")
    print(f"Date range: {df.index.min()} to {df.index.max()}")
    
    # Run analyses
    df = analyze_basic_stats(df, "EURUSD")
    analyze_lead_lag(df, "EURUSD", max_lag=30)
    analyze_granger_causality(df, "EURUSD", max_lag=5)
    analyze_at_different_timeframes(df, "EURUSD")
    analyze_predictability(df, "EURUSD")
    
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    main()
