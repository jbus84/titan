import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.getcwd())
from src.analysis.backtest_dtw_limit import run_backtest
from src.analysis.volatility_analysis import calculate_rolling_vol

def calc_drawdown(pnl_series):
    cum_pnl = pnl_series.cumsum()
    peak = cum_pnl.cummax()
    drawdown = cum_pnl - peak
    return drawdown.min()

def analyze_impact():
    print('=== Volatility Filter Impact Analysis ===')
    
    assets = [
        ("EUR", "data/aligned_eurusd.parquet", "data/dtw_scan_eur.csv"),
        ("JPY", "data/aligned_usdjpy.parquet", "data/dtw_scan_jpy.csv"),
        ("Gold", "data/aligned_futures_spot.parquet", "data/dtw_regime_scan.csv")
    ]
    
    all_trades = []
    
    # 1. Gather Data
    for name, data_path, scan_path in assets:
        print(f"Processing {name}...")
        trades = run_backtest(data_path, scan_path, name)
        if trades.empty: continue
        
        # Get Volatility
        vol_df = calculate_rolling_vol(data_path)
        
        # Merge
        trades['timestamp'] = pd.to_datetime(trades['timestamp'], utc=True)
        vol_df['timestamp'] = pd.to_datetime(vol_df['timestamp'], utc=True)
        trades = trades.sort_values('timestamp')
        vol_df = vol_df.sort_values('timestamp')
        
        merged = pd.merge_asof(trades, vol_df, on='timestamp', direction='backward')
        all_trades.append(merged)
        
    df_all = pd.concat(all_trades, ignore_index=True).sort_values('timestamp')
    df_all = df_all.dropna(subset=['vol_60m'])
    
    # 2. Compare Pre vs Post
    # Filter Condition: Vol > 0.0001
    THRESHOLD = 0.0001
    
    df_filtered = df_all[df_all['vol_60m'] >= THRESHOLD].copy()
    
    # Metrics
    pre_pnl = df_all['pnl_bps'].sum()
    post_pnl = df_filtered['pnl_bps'].sum()
    
    pre_dd = calc_drawdown(df_all['pnl_bps'])
    post_dd = calc_drawdown(df_filtered['pnl_bps'])
    
    pre_trades = len(df_all)
    post_trades = len(df_filtered)
    
    pre_wr = (df_all['pnl_bps'] > 0).mean()
    post_wr = (df_filtered['pnl_bps'] > 0).mean()
    
    print("\n--- IMPACT REPORT ---")
    print(f"{'Metric':<20} | {'Baseline':<10} | {'With Vol Filter':<15} | {'Delta':<10}")
    print("-" * 65)
    print(f"{'Net PnL (bps)':<20} | {pre_pnl:<10.0f} | {post_pnl:<15.0f} | {post_pnl - pre_pnl:+4.0f} bps")
    print(f"{'Max Drawdown':<20} | {pre_dd:<10.0f} | {post_dd:<15.0f} | {post_dd - pre_dd:+4.0f} bps")
    print(f"{'Trade Count':<20} | {pre_trades:<10d} | {post_trades:<15d} | {post_trades - pre_trades:+4d}")
    print(f"{'Win Rate':<20} | {pre_wr:<10.1%} | {post_wr:<15.1%} | {post_wr - pre_wr:+5.1%}")
    print(f"{'Avg PnL':<20} | {df_all['pnl_bps'].mean():<10.2f} | {df_filtered['pnl_bps'].mean():<15.2f} | {df_filtered['pnl_bps'].mean() - df_all['pnl_bps'].mean():+4.2f} bps")

    # 3. Monthly Consistency Check (Did it fix Aug/Sept?)
    df_all['month'] = df_all['timestamp'].dt.month
    df_filtered['month'] = df_filtered['timestamp'].dt.month
    
    print("\n--- Monthly Consistency Check (Worst Months) ---")
    worst_months = [8, 9] # Aug, Sept
    for m in worst_months:
        pnl_old = df_all[df_all['month'] == m]['pnl_bps'].sum()
        pnl_new = df_filtered[df_filtered['month'] == m]['pnl_bps'].sum()
        print(f"Month {m}: {pnl_old:.0f} -> {pnl_new:.0f} ({pnl_new - pnl_old:+.0f} bps)")

if __name__ == '__main__':
    analyze_impact()
