"""
Multi-Pair Limit Order Edge Analysis
====================================
Replicating the EURUSD "Fade Drop" analysis for USDJPY and XAUUSD (Gold).

Hypothesis:
Limit orders placed X bps away from price (fading moves) generate alpha due to mean reversion,
specifically during liquid sessions (London).

Configuration:
- Bar Size: 15 minutes
- Direction: Test both Buy (Fade Drop) and Sell (Fade Rally)
- Sessions: Asian, London, NY
- Filters: All volatility / Extreme Volatility
"""

import pandas as pd
import numpy as np
import polars as pl
from scipy import stats
import glob
import os
import warnings
warnings.filterwarnings('ignore')

def load_data(pair, path_pattern):
    print(f"\nLoading {pair} from {path_pattern}...")
    files = sorted(glob.glob(path_pattern))
    dfs = []
    
    for f in files:
        try:
            # Extract month for progress logging
            month = os.path.basename(f).split('_')[1]
            df = pl.read_parquet(f).to_pandas()
            if 'timestamp' not in df.columns and 'ts' in df.columns:
                df.rename(columns={'ts': 'timestamp'}, inplace=True)
            
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            # Ensure "mid" price
            if 'mid' not in df.columns:
                if 'bid' in df.columns and 'ask' in df.columns:
                    df['mid'] = (df['bid'] + df['ask']) / 2
                elif 'close' in df.columns:
                    df['mid'] = df['close']
            
            dfs.append(df[['timestamp', 'mid']])
            # print(f"  {month}: {len(df):,} ticks")
        except Exception as e:
            print(f"  Error loading {f}: {e}")
            
    if not dfs:
        return None
        
    combined = pd.concat(dfs).set_index('timestamp').sort_index()
    print(f"Total {pair}: {len(combined):,} ticks")
    return combined

def analyze_pair(pair, df, limits, cost_bps):
    print(f"\n" + "="*80)
    print(f"ANALYSIS: {pair} (Cost = {cost_bps} bps)")
    print("="*80)
    
    # Resample to 15 min
    bars = df['mid'].resample('15min').last().dropna().to_frame('price')
    bars['ret'] = bars['price'].pct_change() * 10000  # bps
    bars['next_ret'] = bars['ret'].shift(-1)
    bars['hour'] = bars.index.hour
    bars = bars.dropna()
    
    # Define Sessions
    # Asian: 21-06 UTC
    # London: 07-16 UTC
    # NY: 12-21 UTC
    
    bars['session'] = 'Other'
    bars.loc[bars['hour'].isin([21,22,23,0,1,2,3,4,5,6]), 'session'] = 'Asian'
    bars.loc[bars['hour'].isin(range(7, 16)), 'session'] = 'London'
    # Note: Overlap handled by simple overwriting? Better to test specific windows.
    # We will compute stats for strict London window (07-16)
    
    print(f"{'Limit':>6} | {'Dir':>4} | {'Fills':>6} | {'Gross':>7} | {'Net':>7} | {'Win%':>5} | {'p-val':>6} | {'London Net':>10}")
    print("-" * 80)
    
    for dist in limits:
        # 1. Buy Limit (Fade Drop)
        # Price drops by dist -> we buy. Return is next_ret.
        buy_fills = bars[bars['ret'] < -dist].copy()
        
        # 2. Sell Limit (Fade Rally)
        # Price rises by dist -> we sell. Return is -next_ret.
        sell_fills = bars[bars['ret'] > dist].copy()
        
        # Analyze Buy
        if len(buy_fills) > 20:
            gross = buy_fills['next_ret'].mean()
            net = gross - cost_bps
            win = (buy_fills['next_ret'] > 0).mean() * 100
            _, p = stats.ttest_1samp(buy_fills['next_ret'], 0)
            
            # London specific
            lon_fills = buy_fills[buy_fills['session'] == 'London']
            lon_net = (lon_fills['next_ret'].mean() - cost_bps) if len(lon_fills) > 10 else np.nan
            
            sig = '*' if p < 0.05 else ''
            print(f"{dist:>6} | {'BUY':>4} | {len(buy_fills):>6} | {gross:>7.3f} | {net:>7.3f} | {win:>5.1f} | {p:.4f}{sig} | {lon_net:>10.3f}")
            
        # Analyze Sell
        if len(sell_fills) > 20:
            gross = -sell_fills['next_ret'].mean()
            net = gross - cost_bps
            win = (sell_fills['next_ret'] < 0).mean() * 100
            _, p = stats.ttest_1samp(-sell_fills['next_ret'], 0)
            
            # London specific
            lon_fills = sell_fills[sell_fills['session'] == 'London']
            lon_net = (-lon_fills['next_ret'].mean() - cost_bps) if len(lon_fills) > 10 else np.nan

            sig = '*' if p < 0.05 else ''
            print(f"{dist:>6} | {'SELL':>4} | {len(sell_fills):>6} | {gross:>7.3f} | {net:>7.3f} | {win:>5.1f} | {p:.4f}{sig} | {lon_net:>10.3f}")

def main():
    # 1. USDJPY
    # Path: data/usdjpy/USDJPY_*_ticks.parquet
    # Limits: 5 to 25 bps
    jpy = load_data('USDJPY', 'data/usdjpy/USDJPY_*_ticks.parquet')
    if jpy is not None:
        analyze_pair('USDJPY', jpy, range(3, 20, 2), cost_bps=0.5)
        
    # 2. XAUUSD
    # Path: data/xauusd/tick/XAUUSD_*_ticks.parquet
    # Limits: 10 to 60 bps (Gold moves more)
    gold = load_data('XAUUSD', 'data/xauusd/tick/XAUUSD_*_ticks.parquet')
    if gold is not None:
        # Assuming 1.0 bps cost for Gold (wider spread)
        analyze_pair('XAUUSD', gold, [5, 10, 15, 20, 25, 30, 40, 50], cost_bps=1.0)
        
    # 3. GBPUSD
    # Path: /Users/danielfisher/repositories/forex-directional-forecasting/data/tick/GBPUSD/GBPUSD_*_ticks.parquet
    gbp = load_data('GBPUSD', '/Users/danielfisher/repositories/forex-directional-forecasting/data/tick/GBPUSD/GBPUSD_*_ticks.parquet')
    if gbp is not None:
        # 15min bars, 0.5 bps cost
        analyze_pair('GBPUSD', gbp, range(3, 25, 2), cost_bps=0.5)

if __name__ == "__main__":

    main()
