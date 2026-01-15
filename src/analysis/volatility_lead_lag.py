import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.getcwd())
from src.analysis.backtest_dtw_limit import run_backtest

def get_log_returns(file_path):
    df = pd.read_parquet(file_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
    df = df.sort_values('timestamp').set_index('timestamp')
    df['log_ret'] = np.log(df['spot_close'] / df['spot_close'].shift(1))
    return df['log_ret']

def analyze_lead_lag():
    print('=== Volatility Lead/Lag Analysis ===')
    
    assets = [
        ("EUR", "data/aligned_eurusd.parquet", "data/dtw_scan_eur.csv"),
        # Only testing EUR for speed/representative sample (drivers are similar)
    ]
    
    for name, data_path, scan_path in assets:
        print(f"Processing {name}...")
        
        # 1. Get Trades
        trades = run_backtest(data_path, scan_path, name)
        if trades.empty: continue
        trades['timestamp'] = pd.to_datetime(trades['timestamp'], utc=True)
        trades = trades.sort_values('timestamp')
        
        # 2. Get Returns Series
        log_rets = get_log_returns(data_path)
        
        # 3. Calculate Volatility Vectors
        # We want Vol at T (Trade Time)
        # Lagged Vol: StdDev(T-60 to T) -> "What we know"
        # Future Vol: StdDev(T to T+60) -> "What a perfect model predicts"
        
        # Resample to 1min to match returns
        vol_past = log_rets.rolling(window=60).std()
        
        # For Future Vol, we use a forward-looking window (shift backwards)
        # rolling(60).std() at T gives T-60 to T.
        # shifting by -60 gives T to T+60.
        vol_future = vol_past.shift(-60)
        
        vol_df = pd.DataFrame({
            'vol_past': vol_past,
            'vol_future': vol_future
        })
        
        # 4. Merge
        merged = pd.merge_asof(trades, vol_df, left_on='timestamp', right_index=True, direction='backward')
        merged = merged.dropna()
        
        # 5. Correlation Analysis
        corr_past = merged['vol_past'].corr(merged['pnl_bps'])
        corr_future = merged['vol_future'].corr(merged['pnl_bps'])
        
        print(f"\n--- Results for {name} ---")
        print(f"Correlation (Past Vol vs PnL):   {corr_past:.4f}")
        print(f"Correlation (Future Vol vs PnL): {corr_future:.4f}")
        
        improvement = corr_future - corr_past
        print(f"Predictive Edge (Future - Past): {improvement:.4f}")
        
        if improvement > 0.05:
            print("VERDICT: Predictive Model WORTHWHILE (Future Vol matters more).")
        else:
            print("VERDICT: Predictive Model NOT WORTHWHILE (Past Vol explains most variance).")

if __name__ == '__main__':
    analyze_lead_lag()
