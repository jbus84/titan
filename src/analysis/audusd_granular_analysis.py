"""
AUDUSD Lead-Lag Granular Analysis
==================================
Analyze the "Futures Leads Spot" signal across:
1. Different bar timeframes (1m, 5m, 15m, 30m, 60m)
2. 30-minute periods throughout the day
3. Day of week
"""

import pandas as pd
import numpy as np
import polars as pl
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

def load_data(path='data/aligned_aud_v2.parquet'):
    """Load and prepare AUDUSD data."""
    df = pl.read_parquet(path).sort('timestamp').to_pandas()
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.set_index('timestamp')
    return df


def analyze_by_timeframe(df):
    """Analyze signal at different bar sizes."""
    print("\n" + "="*70)
    print("1. ANALYSIS BY TIMEFRAME")
    print("="*70)
    print("\nQuestion: At what bar size is the signal strongest?")
    print("(Testing: Lagged futures return predicts current spot return)\n")
    
    timeframes = ['1min', '5min', '15min', '30min', '60min']
    
    results = []
    
    for tf in timeframes:
        # Resample
        df_tf = df[['futures_close', 'spot_close']].resample(tf).last().dropna()
        df_tf['fut_ret'] = df_tf['futures_close'].pct_change()
        df_tf['spot_ret'] = df_tf['spot_close'].pct_change()
        
        # Lag 1 regression: fut_ret(t-1) -> spot_ret(t)
        fut = df_tf['fut_ret'].dropna().values
        spot = df_tf['spot_ret'].dropna().values
        
        if len(fut) < 100:
            continue
            
        X = fut[:-1]
        y = spot[1:]
        
        slope, intercept, r_value, p_value, std_err = stats.linregress(X, y)
        
        sig = '***' if p_value < 0.01 else '**' if p_value < 0.05 else '*' if p_value < 0.1 else ''
        
        results.append({
            'Timeframe': tf,
            'N Bars': len(df_tf),
            'Beta (bps)': f"{slope*10000:+.2f}",
            'R²': f"{r_value**2:.6f}",
            'p-value': f"{p_value:.4f}",
            'Sig': sig
        })
        
    print(pd.DataFrame(results).to_string(index=False))


def analyze_by_30min_period(df):
    """Analyze signal by 30-minute period of day."""
    print("\n" + "="*70)
    print("2. ANALYSIS BY 30-MINUTE PERIOD (UTC)")
    print("="*70)
    print("\nQuestion: When during the day is the signal strongest?\n")
    
    # Calculate returns
    df_copy = df.copy()
    df_copy['fut_ret'] = df_copy['futures_close'].pct_change()
    df_copy['spot_ret'] = df_copy['spot_close'].pct_change()
    df_copy['fut_ret_lag1'] = df_copy['fut_ret'].shift(1)
    
    # 30-min period: 0 = 00:00-00:29, 1 = 00:30-00:59, etc.
    df_copy['period'] = df_copy.index.hour * 2 + (df_copy.index.minute >= 30).astype(int)
    
    results = []
    
    for period in sorted(df_copy['period'].unique()):
        subset = df_copy[df_copy['period'] == period].dropna(subset=['fut_ret_lag1', 'spot_ret'])
        
        if len(subset) < 100:
            continue
            
        X = subset['fut_ret_lag1'].values
        y = subset['spot_ret'].values
        
        slope, intercept, r_value, p_value, std_err = stats.linregress(X, y)
        
        hour = period // 2
        minute = ':00' if period % 2 == 0 else ':30'
        time_str = f"{hour:02d}{minute}"
        
        sig = '***' if p_value < 0.01 else '**' if p_value < 0.05 else '*' if p_value < 0.1 else ''
        
        results.append({
            'Period (UTC)': time_str,
            'N': len(subset),
            'Beta (bps)': slope*10000,
            'p-value': p_value,
            'Sig': sig
        })
    
    df_results = pd.DataFrame(results)
    
    # Show top 10 most significant
    df_sorted = df_results.sort_values('p-value')
    print("Top 10 Most Significant Periods:")
    print(df_sorted.head(10).to_string(index=False))
    
    # Show periods with p < 0.1
    significant = df_results[df_results['p-value'] < 0.1]
    print(f"\n{len(significant)} periods with p < 0.1")
    
    # Session breakdown
    print("\n--- By Trading Session ---")
    sessions = {
        'Sydney': (21, 6),   # 21:00 - 06:00 UTC
        'Tokyo': (0, 9),     # 00:00 - 09:00 UTC  
        'London': (7, 16),   # 07:00 - 16:00 UTC
        'New York': (12, 21) # 12:00 - 21:00 UTC
    }
    
    for session, (start_h, end_h) in sessions.items():
        if start_h < end_h:
            session_periods = [i for i in range(48) if start_h <= i//2 < end_h]
        else:  # Wraps around midnight
            session_periods = [i for i in range(48) if i//2 >= start_h or i//2 < end_h]
        
        session_data = df_results[df_results['Period (UTC)'].apply(lambda x: int(x.split(':')[0])*2 + (1 if x.endswith(':30') else 0)).isin(session_periods)]
        
        if len(session_data) > 0:
            avg_beta = session_data['Beta (bps)'].mean()
            min_p = session_data['p-value'].min()
            sig_count = (session_data['p-value'] < 0.1).sum()
            print(f"  {session:10s}: Avg β = {avg_beta:+.2f} bps, Best p = {min_p:.4f}, Sig periods = {sig_count}")


def analyze_by_day_of_week(df):
    """Analyze signal by day of week."""
    print("\n" + "="*70)
    print("3. ANALYSIS BY DAY OF WEEK")
    print("="*70)
    print("\nQuestion: Which days have the strongest signal?\n")
    
    df_copy = df.copy()
    df_copy['fut_ret'] = df_copy['futures_close'].pct_change()
    df_copy['spot_ret'] = df_copy['spot_close'].pct_change()
    df_copy['fut_ret_lag1'] = df_copy['fut_ret'].shift(1)
    df_copy['dow'] = df_copy.index.dayofweek  # 0=Monday, 6=Sunday
    
    days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    
    results = []
    
    for dow in range(7):
        subset = df_copy[df_copy['dow'] == dow].dropna(subset=['fut_ret_lag1', 'spot_ret'])
        
        if len(subset) < 100:
            continue
            
        X = subset['fut_ret_lag1'].values
        y = subset['spot_ret'].values
        
        slope, intercept, r_value, p_value, std_err = stats.linregress(X, y)
        
        sig = '***' if p_value < 0.01 else '**' if p_value < 0.05 else '*' if p_value < 0.1 else ''
        
        results.append({
            'Day': days[dow],
            'N': len(subset),
            'Beta (bps)': f"{slope*10000:+.2f}",
            'R²': f"{r_value**2:.6f}",
            'p-value': f"{p_value:.4f}",
            'Sig': sig
        })
    
    print(pd.DataFrame(results).to_string(index=False))


def main():
    print("="*70)
    print("AUDUSD: FUTURES-LEADS-SPOT GRANULAR ANALYSIS")
    print("="*70)
    
    df = load_data()
    print(f"\nLoaded {len(df)} rows")
    print(f"Date range: {df.index.min()} to {df.index.max()}")
    
    analyze_by_timeframe(df)
    analyze_by_30min_period(df)
    analyze_by_day_of_week(df)
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)


if __name__ == '__main__':
    main()
