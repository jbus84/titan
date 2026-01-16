"""
Volatility-Based Scalping Exploration
======================================
Explore volatility patterns that might be tradeable:

1. Volatility Regimes: Are there distinct high/low vol periods?
2. Vol Mean Reversion: After a vol spike, does it revert?
3. Vol Momentum: Does high vol predict continued high vol?
4. Price Mean Reversion IN High Vol: When vol spikes, do prices snap back?
5. Spread vs Move: In high vol, are moves big enough to overcome spread?
"""

import pandas as pd
import numpy as np
import polars as pl
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

def load_tick_data(months=['202506', '202507', '202508']):
    """Load multiple months of EURUSD tick data."""
    dfs = []
    for month in months:
        try:
            df = pl.read_parquet(f'data/eurusd/EURUSD_{month}_ticks.parquet').to_pandas()
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            dfs.append(df)
            print(f"  Loaded {month}: {len(df):,} ticks")
        except Exception as e:
            print(f"  Error {month}: {e}")
    return pd.concat(dfs)


def analyze_volatility():
    print("="*70)
    print("VOLATILITY-BASED SCALPING EXPLORATION")
    print("="*70)
    
    # Load data
    print("\nLoading tick data...")
    ticks = load_tick_data()
    ticks = ticks.set_index('timestamp').sort_index()
    
    # Resample to 1-second for volatility calculations
    print("\nResampling to 1-second...")
    df = ticks['mid'].resample('1s').agg(['last', 'std', 'count']).dropna()
    df.columns = ['price', 'tick_vol', 'n_ticks']
    
    # Calculate various volatility measures
    print("Calculating volatility measures...")
    
    # 1-second return (bps)
    df['ret_1s'] = df['price'].pct_change() * 10000
    
    # Rolling volatility (30s realized vol)
    df['vol_30s'] = df['ret_1s'].rolling(30).std()
    
    # Volatility of volatility
    df['vol_change'] = df['vol_30s'].pct_change() * 100
    
    # Absolute return (unsigned)
    df['abs_ret'] = df['ret_1s'].abs()
    
    df = df.dropna()
    
    print(f"Dataset: {len(df):,} seconds")
    
    # --- ANALYSIS 1: Volatility Distribution ---
    print("\n" + "="*70)
    print("1. VOLATILITY DISTRIBUTION")
    print("="*70)
    
    vol_percentiles = df['vol_30s'].quantile([0.25, 0.5, 0.75, 0.90, 0.95, 0.99])
    print("\n30-second rolling volatility percentiles:")
    for p, v in vol_percentiles.items():
        print(f"  {p*100:.0f}th percentile: {v:.3f} bps")
    
    # --- ANALYSIS 2: Volatility Regimes ---
    print("\n" + "="*70)
    print("2. VOLATILITY REGIMES")
    print("="*70)
    
    # Define regimes
    vol_low = df['vol_30s'] < vol_percentiles[0.25]
    vol_mid = (df['vol_30s'] >= vol_percentiles[0.25]) & (df['vol_30s'] < vol_percentiles[0.75])
    vol_high = df['vol_30s'] >= vol_percentiles[0.75]
    vol_extreme = df['vol_30s'] >= vol_percentiles[0.95]
    
    print(f"\nRegime distribution:")
    print(f"  Low vol (<25th): {vol_low.mean()*100:.1f}%")
    print(f"  Mid vol (25-75th): {vol_mid.mean()*100:.1f}%")
    print(f"  High vol (>75th): {vol_high.mean()*100:.1f}%")
    print(f"  Extreme vol (>95th): {vol_extreme.mean()*100:.1f}%")
    
    # Move size by regime
    print(f"\nAverage absolute 1s return by regime:")
    print(f"  Low vol: {df.loc[vol_low, 'abs_ret'].mean():.4f} bps")
    print(f"  Mid vol: {df.loc[vol_mid, 'abs_ret'].mean():.4f} bps")
    print(f"  High vol: {df.loc[vol_high, 'abs_ret'].mean():.4f} bps")
    print(f"  Extreme vol: {df.loc[vol_extreme, 'abs_ret'].mean():.4f} bps")
    
    # --- ANALYSIS 3: Mean Reversion After Vol Spike ---
    print("\n" + "="*70)
    print("3. PRICE BEHAVIOR AFTER VOLATILITY SPIKE")
    print("="*70)
    print("When volatility spikes, does price MEAN REVERT?")
    
    # Find volatility spike entries (vol goes from <75th to >90th)
    vol_spike = (df['vol_30s'] > vol_percentiles[0.90]) & (df['vol_30s'].shift(1) < vol_percentiles[0.75])
    
    n_spikes = vol_spike.sum()
    print(f"\nVolatility spikes detected: {n_spikes:,}")
    
    # Forward returns after spike
    for horizon in [10, 30, 60]:
        df[f'fwd_{horizon}s'] = (df['price'].shift(-horizon) / df['price'] - 1) * 10000
    
    # Check if large moves during spikes revert
    spike_idx = df[vol_spike].index
    
    # For each spike, look at the current return and future return
    results = []
    for i, idx in enumerate(spike_idx):
        if i >= len(spike_idx) - 1:
            continue
        try:
            current_ret = df.loc[idx, 'ret_1s']
            fwd_30 = df.loc[idx, 'fwd_30s']
            
            if not np.isnan(current_ret) and not np.isnan(fwd_30):
                results.append({
                    'current_dir': 1 if current_ret > 0 else -1,
                    'current_ret': current_ret,
                    'fwd_30': fwd_30
                })
        except:
            continue
    
    df_spikes = pd.DataFrame(results)
    
    if len(df_spikes) > 100:
        # Mean reversion: if current move is UP, does price go DOWN after?
        up_spikes = df_spikes[df_spikes['current_dir'] == 1]
        down_spikes = df_spikes[df_spikes['current_dir'] == -1]
        
        print(f"\nAfter UP move during spike (n={len(up_spikes)}): next 30s = {up_spikes['fwd_30'].mean():+.3f} bps")
        print(f"After DOWN move during spike (n={len(down_spikes)}): next 30s = {down_spikes['fwd_30'].mean():+.3f} bps")
        
        # T-test for mean reversion
        # If mean-reverting: up moves should be followed by negative, down by positive
        reversion_signal = -df_spikes['current_dir'] * df_spikes['fwd_30']
        t_stat, p_val = stats.ttest_1samp(reversion_signal.values, 0)
        
        avg_reversion = reversion_signal.mean()
        print(f"\nMean reversion signal: {avg_reversion:.3f} bps (p={p_val:.4f})")
        
        if avg_reversion > 1.0 and p_val < 0.05:
            print("✅ SIGNIFICANT MEAN REVERSION during vol spikes!")
        else:
            print("❌ No significant mean reversion")
    
    # --- ANALYSIS 4: Volatility-Based Trade Sizing ---
    print("\n" + "="*70)
    print("4. CAN HIGH VOL OVERCOME SPREAD?")
    print("="*70)
    
    COST_BPS = 1.0  # 1 pip spread
    
    print(f"\nCost = {COST_BPS} bps. How often do 1s moves exceed this?")
    
    for regime, mask in [('Low Vol', vol_low), ('High Vol', vol_high), ('Extreme Vol', vol_extreme)]:
        subset = df.loc[mask, 'abs_ret']
        pct_above_spread = (subset > COST_BPS).mean() * 100
        avg_move = subset.mean()
        print(f"  {regime:12s}: {pct_above_spread:.1f}% moves > {COST_BPS:.1f} bps, avg = {avg_move:.3f} bps")
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)


if __name__ == '__main__':
    analyze_volatility()
