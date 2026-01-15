"""
Limit Order Backtest for DTW Time-Warp Strategy.

Logic:
1. When |Lag| > THRESHOLD, place a limit order on Spot:
   - Lag > 5m (Futures leads): Limit BUY Spot at current Spot price (betting Spot catches up)
   - Lag < -5m (Spot leads): Limit SELL Spot at current Spot price (betting Spot falls back)
2. The order "fills" if price was at that level (we use current price as limit, so it fills immediately in this sim)
3. Exit when Lag reverts to within EXIT_THRESHOLD or after MAX_HOLD minutes.
4. PnL = Price change in the direction of our bet.
"""

import pandas as pd
import numpy as np
import argparse

def run_backtest(aligned_path, scan_path, asset_name):
    print(f"\n=== Limit Order Backtest: {asset_name} ===")
    
    # Load aligned price data
    aligned = pd.read_parquet(aligned_path)
    aligned['timestamp'] = pd.to_datetime(aligned['timestamp'])
    aligned = aligned.sort_values('timestamp').reset_index(drop=True)
    
    # Load DTW scan results
    scan = pd.read_csv(scan_path)
    scan['timestamp'] = pd.to_datetime(scan['timestamp']).dt.tz_localize('UTC')
    
    # Merge to get Lag at each aligned timestamp
    # Scan is every 30 mins, aligned is every 1 min
    # We'll use scan timestamps as signal points
    
    # Parameters
    LAG_THRESHOLD = 5.0  # minutes
    EXIT_THRESHOLD = 1.0  # Lag reverts to within ±1m
    MAX_HOLD = 30  # minutes
    COST_BPS = 1.0  # 1 basis point round-trip cost
    MIN_VOLATILITY = 0.0001 # Volatility Filter (Stop trading if vol < 0.01%)
    
    trades = []

    # Pre-calculate volatility
    # Log Returns
    aligned['log_ret'] = np.log(aligned['spot_close'] / aligned['spot_close'].shift(1))
    # Rolling 60m Volatility
    aligned['vol_60m'] = aligned['log_ret'].rolling(window=60).std()
    
    for idx, row in scan.iterrows():
        ts = row['timestamp']
        lag = row['avg_lag']
        
        if abs(lag) < LAG_THRESHOLD:
            continue  # No signal
        
        # Find entry in aligned data
        entry_idx = aligned[aligned['timestamp'] >= ts].index
        if len(entry_idx) == 0:
            continue
        entry_idx = entry_idx[0]

        # Volatility Filter
        current_vol = aligned.loc[entry_idx, 'vol_60m']
        if current_vol < MIN_VOLATILITY or np.isnan(current_vol):
            continue # Skip trade due to Low Volatility
        
        entry_price = aligned.loc[entry_idx, 'spot_close']
        direction = 1 if lag > 0 else -1  # 1 = Long Spot, -1 = Short Spot
        
        # Simulate holding up to MAX_HOLD minutes
        exit_price = None
        exit_reason = "timeout"
        
        for hold_min in range(1, MAX_HOLD + 1):
            future_idx = entry_idx + hold_min
            if future_idx >= len(aligned):
                break
            
            # Check lag at future time (approximate from next scan)
            future_ts = aligned.loc[future_idx, 'timestamp']
            future_scan = scan[scan['timestamp'] <= future_ts].tail(1)
            
            if len(future_scan) > 0:
                future_lag = future_scan.iloc[0]['avg_lag']
                
                # Exit if lag reverted
                if abs(future_lag) < EXIT_THRESHOLD:
                    exit_price = aligned.loc[future_idx, 'spot_close']
                    exit_reason = "reversion"
                    break
        
        if exit_price is None:
            # Timeout - exit at MAX_HOLD
            final_idx = min(entry_idx + MAX_HOLD, len(aligned) - 1)
            exit_price = aligned.loc[final_idx, 'spot_close']
        
        # PnL
        pnl_bps = (exit_price / entry_price - 1) * 10000 * direction
        pnl_bps -= COST_BPS  # Subtract cost
        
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
        return pd.DataFrame()
    
    # Results
    print(f"\nTotal Trades: {len(df_trades)}")
    print(f"Win Rate: {(df_trades['pnl_bps'] > 0).mean():.2%}")
    print(f"Avg PnL per Trade: {df_trades['pnl_bps'].mean():.2f} bps")
    print(f"Total PnL: {df_trades['pnl_bps'].sum():.2f} bps")
    print(f"Sharpe (Annualized): {df_trades['pnl_bps'].mean() / df_trades['pnl_bps'].std() * np.sqrt(252 * 24):.2f}")
    
    # By Direction
    print("\nBy Direction:")
    print(df_trades.groupby('direction')['pnl_bps'].agg(['count', 'mean', 'sum']))
    
    # By Exit Reason
    print("\nBy Exit Reason:")
    print(df_trades.groupby('exit_reason')['pnl_bps'].agg(['count', 'mean']))
    
    return df_trades

def main():
    # Gold
    run_backtest(
        aligned_path="data/aligned_futures_spot.parquet",
        scan_path="data/dtw_regime_scan.csv",
        asset_name="GOLD"
    )
    
    # EUR
    run_backtest(
        aligned_path="data/aligned_eurusd.parquet",
        scan_path="data/dtw_scan_eur.csv",
        asset_name="EURUSD"
    )

if __name__ == "__main__":
    main()
