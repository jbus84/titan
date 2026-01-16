"""
Add JPY backtest to the limit order backtest script.
"""
import pandas as pd
import numpy as np

def run_backtest(aligned_path, scan_path, asset_name):
    print(f"\n=== Limit Order Backtest: {asset_name} ===")
    
    aligned = pd.read_parquet(aligned_path)
    aligned['timestamp'] = pd.to_datetime(aligned['timestamp'])
    aligned = aligned.sort_values('timestamp').reset_index(drop=True)
    
    scan = pd.read_csv(scan_path)
    scan['timestamp'] = pd.to_datetime(scan['timestamp']).dt.tz_localize('UTC')
    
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
        exit_reason = "timeout"
        
        for hold_min in range(1, MAX_HOLD + 1):
            future_idx = entry_idx + hold_min
            if future_idx >= len(aligned):
                break
            
            future_ts = aligned.loc[future_idx, 'timestamp']
            future_scan = scan[scan['timestamp'] <= future_ts].tail(1)
            
            if len(future_scan) > 0:
                future_lag = future_scan.iloc[0]['avg_lag']
                if abs(future_lag) < EXIT_THRESHOLD:
                    exit_price = aligned.loc[future_idx, 'spot_close']
                    exit_reason = "reversion"
                    break
        
        if exit_price is None:
            final_idx = min(entry_idx + MAX_HOLD, len(aligned) - 1)
            exit_price = aligned.loc[final_idx, 'spot_close']
        
        pnl_bps = (exit_price / entry_price - 1) * 10000 * direction
        pnl_bps -= COST_BPS
        
        trades.append({
            'timestamp': ts,
            'direction': 'LONG' if direction == 1 else 'SHORT',
            'entry_price': entry_price,
            'exit_price': exit_price,
            'exit_reason': exit_reason,
            'pnl_bps': pnl_bps
        })
    
    df_trades = pd.DataFrame(trades)
    
    if len(df_trades) == 0:
        print("No trades executed!")
        return
    
    # Calculate gross metrics (before cost)
    df_trades['pnl_gross'] = df_trades['pnl_bps'] + COST_BPS
    
    print(f"\nTotal Trades: {len(df_trades)}")
    print(f"Gross Win Rate (before cost): {(df_trades['pnl_gross'] > 0).mean():.2%}")
    print(f"Net Win Rate (after {COST_BPS} bps cost): {(df_trades['pnl_bps'] > 0).mean():.2%}")
    print(f"Avg PnL per Trade (gross): {df_trades['pnl_gross'].mean():.2f} bps")
    print(f"Avg PnL per Trade (net): {df_trades['pnl_bps'].mean():.2f} bps")
    print(f"Total PnL (net): {df_trades['pnl_bps'].sum():.2f} bps")
    print(f"Sharpe (Annualized): {df_trades['pnl_bps'].mean() / df_trades['pnl_bps'].std() * np.sqrt(252 * 24):.2f}")
    
    print("\nBy Direction:")
    print(df_trades.groupby('direction')['pnl_bps'].agg(['count', 'mean', 'sum']))
    
    print("\nBy Exit Reason:")
    print(df_trades.groupby('exit_reason')['pnl_bps'].agg(['count', 'mean']))

if __name__ == "__main__":
    run_backtest(
        aligned_path="data/aligned_usdjpy.parquet",
        scan_path="data/dtw_scan_jpy.csv",
        asset_name="USDJPY"
    )
