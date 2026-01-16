import pandas as pd
import numpy as np
import sys
import os
import matplotlib.pyplot as plt

sys.path.append(os.getcwd())
from src.analysis.backtest_dtw_limit import run_backtest

def calculate_rolling_vol(file_path, window=60):
    """
    Load parquet and calculate rolling volatility (std dev of log returns).
    """
    df = pd.read_parquet(file_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
    df = df.sort_values('timestamp')
    
    # Calculate Log Returns
    # Using Spot prices for volatility metric (accessible to retail)
    df['log_ret'] = np.log(df['spot_close'] / df['spot_close'].shift(1))
    
    # Rolling Volatility (annualized is common, but basic std is fine for relative)
    # 1-minute returns std dev over 'window' minutes
    df['vol_60m'] = df['log_ret'].rolling(window=window).std()
    
    # Annualized Vol (approx): std * sqrt(252*1440) -> just use raw std for relative binning
    # Return subset for merging
    return df[['timestamp', 'vol_60m']].copy()

def analyze_volatility():
    print('=== Volatility Regime Analysis ===')
    
    # 1. Define Assets
    assets = [
        ("EUR", "data/aligned_eurusd.parquet", "data/dtw_scan_eur.csv"),
        ("JPY", "data/aligned_usdjpy.parquet", "data/dtw_scan_jpy.csv"),
        ("Gold", "data/aligned_futures_spot.parquet", "data/dtw_regime_scan.csv")
    ]
    
    all_trades = []
    
    for name, data_path, scan_path in assets:
        print(f"Processing {name}...")
        
        # Get Trades
        trades = run_backtest(data_path, scan_path, name)
        if trades.empty:
            continue
            
        # Get Volatility
        vol_df = calculate_rolling_vol(data_path)
        
        # Merge Volatility onto Trades (as of Entry Time)
        # Ensure timezone consistency
        trades['timestamp'] = pd.to_datetime(trades['timestamp'], utc=True)
        vol_df['timestamp'] = pd.to_datetime(vol_df['timestamp'], utc=True)
        
        # Merge using merge_asof (trades might not be exactly on the minute, or backward mapping)
        trades = trades.sort_values('timestamp')
        vol_df = vol_df.sort_values('timestamp')
        
        merged = pd.merge_asof(
            trades, 
            vol_df, 
            on='timestamp', 
            direction='backward'
        )
        
        all_trades.append(merged)
        
    # Combine all
    df_all = pd.concat(all_trades, ignore_index=True)
    df_all = df_all.dropna(subset=['vol_60m'])
    
    # 2. Binning Analysis
    # Create Deciles
    df_all['vol_decile'] = pd.qcut(df_all['vol_60m'], 10, labels=False)
    
    stats = df_all.groupby('vol_decile').agg({
        'pnl_bps': ['count', 'mean', 'sum'],
        'vol_60m': ['min', 'mean', 'max']
    })
    
    # Calculate Win Rate
    win_rates = df_all.groupby('vol_decile')['pnl_bps'].apply(lambda x: (x > 0).mean())
    stats['win_rate'] = win_rates
    
    print("\n--- Performance by Volatility Decile (0=Lowest, 9=Highest) ---")
    # Flatten columns
    stats.columns = ['Trades', 'Avg PnL', 'Net PnL', 'Min Vol', 'Avg Vol', 'Max Vol', 'Win Rate']
    print(stats)
    
    # 3. Identify Regimes
    # Interpret results
    print("\n--- Interpretation ---")
    low_vol = stats.iloc[0:3] # Bottom 30%
    mid_vol = stats.iloc[3:8] # Middle 50%
    high_vol = stats.iloc[8:] # Top 20%
    
    print(f"Low Volatility (Decile 0-2): Avg PnL = {low_vol['Avg PnL'].mean():.2f} bps")
    print(f"Mid Volatility (Decile 3-7): Avg PnL = {mid_vol['Avg PnL'].mean():.2f} bps")
    print(f"High Volatility (Decile 8-9): Avg PnL = {high_vol['Avg PnL'].mean():.2f} bps")
    
    # 4. Correlation
    corr = df_all['vol_60m'].corr(df_all['pnl_bps'])
    print(f"\nCorrelation (Vol vs PnL): {corr:.4f}")

if __name__ == '__main__':
    analyze_volatility()
