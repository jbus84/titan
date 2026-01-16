"""
Walk-Forward Validation for DTW Strategy.
Tests the strategy on rolling out-of-sample windows.
"""
import pandas as pd
import numpy as np
from datetime import timedelta

def run_wfo(scan_path, aligned_path, asset_name):
    print(f"\n=== Walk-Forward Validation: {asset_name} ===")
    
    scan = pd.read_csv(scan_path)
    scan['timestamp'] = pd.to_datetime(scan['timestamp']).dt.tz_localize('UTC')
    aligned = pd.read_parquet(aligned_path)
    aligned['timestamp'] = pd.to_datetime(aligned['timestamp'])
    aligned = aligned.sort_values('timestamp').reset_index(drop=True)
    
    # Parameters (fixed - no optimization in this simple WFO)
    LAG_THRESHOLD = 5.0
    EXIT_THRESHOLD = 1.0
    MAX_HOLD = 30
    COST_BPS = 1.0
    
    # Walk-Forward: 2-month training, 1-month test, rolling
    TRAIN_MONTHS = 2
    TEST_MONTHS = 1
    
    # Get date range
    min_date = scan['timestamp'].min()
    max_date = scan['timestamp'].max()
    
    results = []
    current_start = min_date + timedelta(days=TRAIN_MONTHS * 30)  # Skip first training period
    
    while current_start < max_date:
        test_end = current_start + timedelta(days=TEST_MONTHS * 30)
        
        # Filter scan for test window
        test_scan = scan[(scan['timestamp'] >= current_start) & (scan['timestamp'] < test_end)]
        
        if len(test_scan) == 0:
            current_start = test_end
            continue
        
        # Run trades for this window
        window_pnls = []
        for idx, row in test_scan.iterrows():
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
            window_pnls.append(pnl)
        
        if len(window_pnls) > 0:
            results.append({
                'window_start': current_start,
                'window_end': test_end,
                'n_trades': len(window_pnls),
                'total_pnl': sum(window_pnls),
                'avg_pnl': np.mean(window_pnls),
                'win_rate': np.mean([p > 0 for p in window_pnls])
            })
        
        current_start = test_end
    
    df = pd.DataFrame(results)
    
    print(f"\nNumber of OOS Windows: {len(df)}")
    print(f"Windows with +ve PnL: {(df['total_pnl'] > 0).sum()} / {len(df)} ({(df['total_pnl'] > 0).mean():.0%})")
    print(f"\nPer-Window Summary:")
    print(df[['window_start', 'n_trades', 'total_pnl', 'avg_pnl', 'win_rate']].to_string())
    print(f"\n--- Overall OOS Performance ---")
    print(f"Total OOS PnL: {df['total_pnl'].sum():.2f} bps")
    print(f"Avg PnL per Window: {df['total_pnl'].mean():.2f} bps")
    print(f"Consistency (% +ve windows): {(df['total_pnl'] > 0).mean():.0%}")

if __name__ == "__main__":
    run_wfo('data/dtw_regime_scan.csv', 'data/aligned_futures_spot.parquet', 'GOLD')
    run_wfo('data/dtw_scan_eur.csv', 'data/aligned_eurusd.parquet', 'EURUSD')
    run_wfo('data/dtw_scan_jpy.csv', 'data/aligned_usdjpy.parquet', 'USDJPY')
