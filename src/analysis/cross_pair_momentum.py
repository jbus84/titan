"""
Cross-Pair Tick Momentum Analysis
==================================
Hypothesis: Do FX pairs build momentum/pressure in unison?
If so, we can detect early momentum in one pair and trade others.

Analysis:
1. Load tick data for EURUSD, USDJPY
2. Resample to 1-second for alignment
3. Calculate rolling momentum (e.g., 30-sec, 1-min price change)
4. Test cross-correlation of momentum between pairs
5. Check if momentum in one pair leads the other
"""

import pandas as pd
import numpy as np
import polars as pl
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

def load_tick_month(pair, month):
    """Load a single month of tick data."""
    if pair == 'XAUUSD':
        path = f'data/xauusd/tick/{pair}_{month}_ticks.parquet'
    else:
        path = f'data/{pair.lower()}/{pair}_{month}_ticks.parquet'
    
    try:
        df = pl.read_parquet(path)
        # Standardize column names
        cols = df.columns
        if 'timestamp' not in cols and 'ts' in cols:
            df = df.rename({'ts': 'timestamp'})
        if 'mid' not in cols:
            if 'bid' in cols and 'ask' in cols:
                df = df.with_columns(((pl.col('bid') + pl.col('ask')) / 2).alias('mid'))
            elif 'close' in cols:
                df = df.with_columns(pl.col('close').alias('mid'))
        return df
    except Exception as e:
        print(f"Error loading {pair} {month}: {e}")
        return None


def analyze_cross_pair_momentum():
    print("="*70)
    print("CROSS-PAIR TICK MOMENTUM ANALYSIS")
    print("="*70)
    
    # Load sample data (one month for speed)
    month = '202506'  # Mid-year, should have good data
    
    print(f"\nLoading tick data for {month}...")
    
    eur = load_tick_month('EURUSD', month)
    jpy = load_tick_month('USDJPY', month)
    
    if eur is None or jpy is None:
        print("Failed to load data")
        return
    
    print(f"  EURUSD: {len(eur):,} ticks")
    print(f"  USDJPY: {len(jpy):,} ticks")
    
    # Convert to pandas and resample to 1-second
    print("\nResampling to 1-second bars...")
    
    eur_pd = eur.to_pandas()
    jpy_pd = jpy.to_pandas()
    
    eur_pd['timestamp'] = pd.to_datetime(eur_pd['timestamp'])
    jpy_pd['timestamp'] = pd.to_datetime(jpy_pd['timestamp'])
    
    eur_1s = eur_pd.set_index('timestamp')['mid'].resample('1s').last()
    jpy_1s = jpy_pd.set_index('timestamp')['mid'].resample('1s').last()
    
    # Align to common timestamps
    print("Aligning timestamps...")
    aligned = pd.DataFrame({
        'eur': eur_1s,
        'jpy': jpy_1s
    }).dropna()
    
    print(f"Aligned bars: {len(aligned):,}")
    
    # Calculate momentum (rolling returns)
    print("\nCalculating momentum...")
    
    for window in [10, 30, 60]:  # seconds
        aligned[f'eur_mom_{window}s'] = aligned['eur'].pct_change(window) * 10000  # bps
        aligned[f'jpy_mom_{window}s'] = aligned['jpy'].pct_change(window) * 10000  # bps
    
    # Drop NaN
    aligned = aligned.dropna()
    
    # --- ANALYSIS 1: Contemporaneous Correlation ---
    print("\n" + "="*70)
    print("1. CONTEMPORANEOUS MOMENTUM CORRELATION")
    print("="*70)
    print("Do pairs build momentum at the same time?")
    
    for window in [10, 30, 60]:
        corr = aligned[f'eur_mom_{window}s'].corr(aligned[f'jpy_mom_{window}s'])
        print(f"  {window}s momentum: corr = {corr:.4f}")
    
    # --- ANALYSIS 2: Lead-Lag in Momentum ---
    print("\n" + "="*70)
    print("2. LEAD-LAG IN MOMENTUM")
    print("="*70)
    print("Does momentum in one pair PREDICT momentum in the other?")
    
    # Use 30-second momentum
    eur_mom = aligned['eur_mom_30s'].values
    jpy_mom = aligned['jpy_mom_30s'].values
    
    print("\nEURUSD momentum predicting USDJPY (EUR leads):")
    for lag in [1, 5, 10, 30, 60]:
        if lag >= len(eur_mom):
            continue
        X = eur_mom[:-lag]
        y = jpy_mom[lag:]
        slope, _, r, p, _ = stats.linregress(X, y)
        sig = '***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.1 else ''
        print(f"  Lag {lag:2d}s: β={slope:.4f}, R²={r**2:.6f}, p={p:.4f} {sig}")
    
    print("\nUSDJPY momentum predicting EURUSD (JPY leads):")
    for lag in [1, 5, 10, 30, 60]:
        if lag >= len(jpy_mom):
            continue
        X = jpy_mom[:-lag]
        y = eur_mom[lag:]
        slope, _, r, p, _ = stats.linregress(X, y)
        sig = '***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.1 else ''
        print(f"  Lag {lag:2d}s: β={slope:.4f}, R²={r**2:.6f}, p={p:.4f} {sig}")
    
    # --- ANALYSIS 3: Unified Pressure Signal ---
    print("\n" + "="*70)
    print("3. UNIFIED PRESSURE SIGNAL")
    print("="*70)
    print("When BOTH pairs move in 'dollar' direction together...")
    
    # EURUSD up = USD weak, USDJPY down = USD weak
    # So we want: EUR momentum > 0 AND JPY momentum < 0 -> USD weakness
    
    usd_weak = (aligned['eur_mom_30s'] > 1) & (aligned['jpy_mom_30s'] < -1)  # Both signaling USD weak
    usd_strong = (aligned['eur_mom_30s'] < -1) & (aligned['jpy_mom_30s'] > 1)  # Both signaling USD strong
    
    print(f"\n  'USD Weak' signals (EUR up, JPY down): {usd_weak.sum():,} ({usd_weak.mean()*100:.2f}%)")
    print(f"  'USD Strong' signals (EUR down, JPY up): {usd_strong.sum():,} ({usd_strong.mean()*100:.2f}%)")
    
    # What happens to EUR after unified USD signal?
    print("\nWhat happens to EURUSD 30s after 'Unified USD Weak' signal?")
    
    # Next bar EUR return after USD weak signal
    aligned['eur_next_30s'] = aligned['eur'].pct_change(30).shift(-30) * 10000
    
    weak_subset = aligned[usd_weak].dropna(subset=['eur_next_30s'])
    strong_subset = aligned[usd_strong].dropna(subset=['eur_next_30s'])
    
    if len(weak_subset) > 100:
        avg_after_weak = weak_subset['eur_next_30s'].mean()
        t_stat, p_val = stats.ttest_1samp(weak_subset['eur_next_30s'].values, 0)
        print(f"  After 'USD Weak': EUR moves {avg_after_weak:+.2f} bps (n={len(weak_subset)}, p={p_val:.4f})")
    
    if len(strong_subset) > 100:
        avg_after_strong = strong_subset['eur_next_30s'].mean()
        t_stat, p_val = stats.ttest_1samp(strong_subset['eur_next_30s'].values, 0)
        print(f"  After 'USD Strong': EUR moves {avg_after_strong:+.2f} bps (n={len(strong_subset)}, p={p_val:.4f})")
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)


if __name__ == '__main__':
    analyze_cross_pair_momentum()
