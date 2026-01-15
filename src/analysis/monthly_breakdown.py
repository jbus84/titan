"""
Monthly Performance Breakdown for DTW Strategy.
"""
import pandas as pd
import numpy as np

def run_monthly(scan_path, aligned_path, asset_name):
    print(f"\n=== Monthly Breakdown: {asset_name} ===")
    
    scan = pd.read_csv(scan_path)
    scan['timestamp'] = pd.to_datetime(scan['timestamp']).dt.tz_localize('UTC')
    aligned = pd.read_parquet(aligned_path)
    aligned['timestamp'] = pd.to_datetime(aligned['timestamp'])
    aligned = aligned.sort_values('timestamp').reset_index(drop=True)
    
    LAG_THRESHOLD = 5.0
    EXIT_THRESHOLD = 1.0
    MAX_HOLD = 30
    COST_BPS = 1.0
    
    trades = []
    for idx, row in scan.iterrows():
        ts = row['timestamp']
        lag = row['avg_lag']
        
        if abs(lag) < LAG_THRESHOLD:
            continue
        
        entry_idx = aligned[aligned['timestamp'] >= ts].index
        if len(entry_idx) == 0:
            continue
        entry_idx = entry_idx[0]
        
        entry_price = aligned.loc[entry_idx, 'spot_close']
        direction = 1 if lag > 0 else -1
        exit_price = None
        
        for hold_min in range(1, MAX_HOLD + 1):
            future_idx = entry_idx + hold_min
            if future_idx >= len(aligned):
                break
            future_ts = aligned.loc[future_idx, 'timestamp']
            future_scan = scan[scan['timestamp'] <= future_ts].tail(1)
            if len(future_scan) > 0:
                if abs(future_scan.iloc[0]['avg_lag']) < EXIT_THRESHOLD:
                    exit_price = aligned.loc[future_idx, 'spot_close']
                    break
        
        if exit_price is None:
            final_idx = min(entry_idx + MAX_HOLD, len(aligned) - 1)
            exit_price = aligned.loc[final_idx, 'spot_close']
        
        pnl = (exit_price / entry_price - 1) * 10000 * direction - COST_BPS
        trades.append({
            'timestamp': ts,
            'month': ts.strftime('%Y-%m'),
            'pnl': pnl
        })
    
    df = pd.DataFrame(trades)
    
    monthly = df.groupby('month').agg({
        'pnl': ['count', 'sum', 'mean', lambda x: (x > 0).mean()]
    }).round(2)
    monthly.columns = ['n_trades', 'total_pnl', 'avg_pnl', 'win_rate']
    
    print("\nMonthly Performance:")
    print(monthly.to_string())
    print(f"\n--- Summary ---")
    print(f"Profitable Months: {(monthly['total_pnl'] > 0).sum()} / {len(monthly)} ({(monthly['total_pnl'] > 0).mean():.0%})")
    print(f"Best Month: {monthly['total_pnl'].max():.0f} bps")
    print(f"Worst Month: {monthly['total_pnl'].min():.0f} bps")

if __name__ == "__main__":
    run_monthly('data/dtw_regime_scan.csv', 'data/aligned_futures_spot.parquet', 'GOLD')
    run_monthly('data/dtw_scan_eur.csv', 'data/aligned_eurusd.parquet', 'EURUSD')
    run_monthly('data/dtw_scan_jpy.csv', 'data/aligned_usdjpy.parquet', 'USDJPY')
