"""
REAL-TIME DTW Backtest (No Lookahead)
======================================
Uses a SHORT trailing window (5-min) to detect dislocations in real-time.
Trades the reversion with proper causality - signal uses only PAST data.
"""

import pandas as pd
import numpy as np
import polars as pl
from tqdm import tqdm
from dtaidistance.dtw import warping_path

def compute_dtw_lag(fut_window, spot_window):
    """Compute DTW lag from normalized windows."""
    min_f, max_f = np.min(fut_window), np.max(fut_window)
    min_s, max_s = np.min(spot_window), np.max(spot_window)
    
    if (max_f == min_f) or (max_s == min_s):
        return np.nan
        
    norm_f = (fut_window - min_f) / (max_f - min_f)
    norm_s = (spot_window - min_s) / (max_s - min_s)
    
    try:
        path = warping_path(norm_f, norm_s)
        lags = [j - i for (i, j) in path]
        return np.mean(lags)
    except:
        return np.nan


def run_realtime_backtest(aligned_path, asset_name):
    print(f"\n=== Real-Time DTW Backtest: {asset_name} ===")
    
    # Load data
    df = pl.read_parquet(aligned_path)
    df = df.sort('timestamp')
    
    timestamps = df['timestamp'].to_numpy()
    fut = df['futures_close'].to_numpy()
    spot = df['spot_close'].to_numpy()
    
    # Parameters
    DTW_WINDOW = 5  # 5-minute trailing window
    LAG_THRESHOLD = 0.5  # Entry threshold (in bars)
    EXIT_THRESHOLD = 0.2  # Reversion exit threshold
    MAX_HOLD = 30  # minutes
    COST_BPS = 1.0  # Round-trip cost
    MIN_GAP = 30  # Minimum bars between trades (avoid overtrading)
    
    print(f"DTW Window: {DTW_WINDOW} mins")
    print(f"Entry Threshold: {LAG_THRESHOLD} bars")
    print(f"Exit Threshold: {EXIT_THRESHOLD} bars")
    print(f"Max Hold: {MAX_HOLD} mins")
    
    trades = []
    last_trade_idx = -MIN_GAP  # Allow first trade
    
    # Iterate through each bar (after warmup)
    for i in tqdm(range(DTW_WINDOW, len(fut) - MAX_HOLD)):
        
        # Skip if too close to last trade
        if i - last_trade_idx < MIN_GAP:
            continue
        
        # Compute current lag using TRAILING window only
        current_lag = compute_dtw_lag(fut[i-DTW_WINDOW:i], spot[i-DTW_WINDOW:i])
        
        if np.isnan(current_lag):
            continue
        
        # Check entry signal
        if abs(current_lag) < LAG_THRESHOLD:
            continue  # No signal
        
        # ENTRY
        entry_idx = i
        entry_price = spot[i]
        direction = 1 if current_lag > 0 else -1  # 1 = Long Spot (bet it catches up)
        
        # Simulate holding
        exit_price = None
        exit_reason = "timeout"
        exit_idx = None
        
        for hold_min in range(1, MAX_HOLD + 1):
            future_idx = entry_idx + hold_min
            if future_idx >= len(fut):
                break
            
            # Compute current lag at future point
            future_lag = compute_dtw_lag(
                fut[future_idx-DTW_WINDOW:future_idx], 
                spot[future_idx-DTW_WINDOW:future_idx]
            )
            
            if np.isnan(future_lag):
                continue
            
            # Check reversion
            if abs(future_lag) < EXIT_THRESHOLD:
                exit_price = spot[future_idx]
                exit_reason = "reversion"
                exit_idx = future_idx
                break
        
        if exit_price is None:
            # Timeout
            exit_idx = min(entry_idx + MAX_HOLD, len(spot) - 1)
            exit_price = spot[exit_idx]
        
        # Calculate PnL
        pnl_bps = (exit_price / entry_price - 1) * 10000 * direction
        pnl_bps -= COST_BPS
        
        trades.append({
            'timestamp': timestamps[entry_idx],
            'direction': 'LONG' if direction == 1 else 'SHORT',
            'entry_price': entry_price,
            'exit_price': exit_price,
            'exit_reason': exit_reason,
            'pnl_bps': pnl_bps,
            'hold_time': exit_idx - entry_idx
        })
        
        last_trade_idx = i
    
    df_trades = pd.DataFrame(trades)
    
    if len(df_trades) == 0:
        print("No trades executed!")
        return pd.DataFrame()
    
    # Results
    print(f"\n--- Results ---")
    print(f"Total Trades: {len(df_trades)}")
    print(f"Win Rate: {(df_trades['pnl_bps'] > 0).mean():.2%}")
    print(f"Avg PnL per Trade: {df_trades['pnl_bps'].mean():.2f} bps")
    print(f"Total PnL: {df_trades['pnl_bps'].sum():.2f} bps")
    print(f"Sharpe (Annualized): {df_trades['pnl_bps'].mean() / df_trades['pnl_bps'].std() * np.sqrt(252 * 24):.2f}")
    print(f"Avg Hold Time: {df_trades['hold_time'].mean():.1f} mins")
    
    # By Direction
    print("\nBy Direction:")
    print(df_trades.groupby('direction')['pnl_bps'].agg(['count', 'mean', 'sum']))
    
    # By Exit Reason
    print("\nBy Exit Reason:")
    print(df_trades.groupby('exit_reason')['pnl_bps'].agg(['count', 'mean']))
    
    return df_trades


def main():
    # Gold
    trades_gold = run_realtime_backtest(
        "data/aligned_futures_spot.parquet",
        "Gold"
    )
    
    # EUR
    trades_eur = run_realtime_backtest(
        "data/aligned_eurusd.parquet", 
        "EUR"
    )
    
    # Summary
    if not trades_gold.empty and not trades_eur.empty:
        total_pnl = trades_gold['pnl_bps'].sum() + trades_eur['pnl_bps'].sum()
        print(f"\n=== COMBINED TOTAL: {total_pnl:.2f} bps ===")


if __name__ == '__main__':
    main()
