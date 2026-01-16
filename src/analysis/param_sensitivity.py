"""
Parameter Sensitivity Analysis for DTW Strategy.
Tests different lag thresholds and exit thresholds.
"""
import pandas as pd
import numpy as np

def run_sensitivity(scan_path, aligned_path, asset_name):
    print(f"\n=== Parameter Sensitivity: {asset_name} ===")
    
    scan = pd.read_csv(scan_path)
    scan['timestamp'] = pd.to_datetime(scan['timestamp']).dt.tz_localize('UTC')
    aligned = pd.read_parquet(aligned_path)
    aligned['timestamp'] = pd.to_datetime(aligned['timestamp'])
    aligned = aligned.sort_values('timestamp').reset_index(drop=True)
    
    # Test parameters
    LAG_THRESHOLDS = [3, 4, 5, 6, 7, 8, 10]
    EXIT_THRESHOLDS = [0.5, 1.0, 2.0]
    MAX_HOLD = 30
    COST_BPS = 1.0
    
    results = []
    
    for lag_thresh in LAG_THRESHOLDS:
        for exit_thresh in EXIT_THRESHOLDS:
            pnls = []
            
            for idx, row in scan.iterrows():
                ts = row['timestamp']
                lag = row['avg_lag']
                
                if abs(lag) < lag_thresh:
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
                        if abs(future_scan.iloc[0]['avg_lag']) < exit_thresh:
                            exit_price = aligned.loc[future_idx, 'spot_close']
                            break
                
                if exit_price is None:
                    final_idx = min(entry_idx + MAX_HOLD, len(aligned) - 1)
                    exit_price = aligned.loc[final_idx, 'spot_close']
                
                pnl = (exit_price / entry_price - 1) * 10000 * direction - COST_BPS
                pnls.append(pnl)
            
            if len(pnls) > 0:
                results.append({
                    'lag_thresh': lag_thresh,
                    'exit_thresh': exit_thresh,
                    'n_trades': len(pnls),
                    'total_pnl': sum(pnls),
                    'avg_pnl': np.mean(pnls),
                    'sharpe': np.mean(pnls) / np.std(pnls) * np.sqrt(252 * 24) if np.std(pnls) > 0 else 0
                })
    
    df = pd.DataFrame(results)
    
    # Pivot for readability
    print("\nTotal PnL by Parameters:")
    pivot = df.pivot(index='lag_thresh', columns='exit_thresh', values='total_pnl')
    print(pivot.round(0))
    
    print("\nAvg PnL per Trade by Parameters:")
    pivot_avg = df.pivot(index='lag_thresh', columns='exit_thresh', values='avg_pnl')
    print(pivot_avg.round(2))
    
    print("\nSharpe by Parameters:")
    pivot_sharpe = df.pivot(index='lag_thresh', columns='exit_thresh', values='sharpe')
    print(pivot_sharpe.round(2))

if __name__ == "__main__":
    run_sensitivity('data/dtw_regime_scan.csv', 'data/aligned_futures_spot.parquet', 'GOLD')
    run_sensitivity('data/dtw_scan_eur.csv', 'data/aligned_eurusd.parquet', 'EURUSD')
    run_sensitivity('data/dtw_scan_jpy.csv', 'data/aligned_usdjpy.parquet', 'USDJPY')
