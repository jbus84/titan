"""
DTW Window Size Sweep
======================
Test multiple trailing window sizes to find optimal signal.
Hypothesis: Longer windows capture more meaningful (tradeable) dislocations.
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


def run_backtest_with_window(fut, spot, timestamps, window_size, threshold_pct=0.15):
    """
    Run backtest with specified window size.
    threshold_pct: Entry threshold as percentage of window size.
    """
    
    lag_threshold = window_size * threshold_pct  # Scale threshold with window
    exit_threshold = lag_threshold * 0.3  # Exit at 30% of entry threshold
    max_hold = 30
    cost_bps = 1.0
    min_gap = max(30, window_size)  # At least window_size between trades
    
    trades = []
    last_trade_idx = -min_gap
    
    for i in range(window_size, len(fut) - max_hold, 5):  # Stride of 5 for speed
        
        if i - last_trade_idx < min_gap:
            continue
        
        current_lag = compute_dtw_lag(fut[i-window_size:i], spot[i-window_size:i])
        
        if np.isnan(current_lag) or abs(current_lag) < lag_threshold:
            continue
        
        # Entry
        entry_idx = i
        entry_price = spot[i]
        direction = 1 if current_lag > 0 else -1
        
        # Simulate
        exit_price = None
        exit_reason = "timeout"
        
        for hold_min in range(1, max_hold + 1):
            future_idx = entry_idx + hold_min
            if future_idx >= len(fut):
                break
            
            future_lag = compute_dtw_lag(
                fut[future_idx-window_size:future_idx], 
                spot[future_idx-window_size:future_idx]
            )
            
            if np.isnan(future_lag):
                continue
            
            if abs(future_lag) < exit_threshold:
                exit_price = spot[future_idx]
                exit_reason = "reversion"
                break
        
        if exit_price is None:
            exit_idx = min(entry_idx + max_hold, len(spot) - 1)
            exit_price = spot[exit_idx]
        
        pnl_bps = (exit_price / entry_price - 1) * 10000 * direction
        pnl_bps -= cost_bps
        
        trades.append({
            'pnl_bps': pnl_bps,
            'direction': direction,
            'exit_reason': exit_reason
        })
        
        last_trade_idx = i
    
    return trades


def main():
    print("=== DTW Window Size Sweep ===")
    
    # Load Gold data
    df = pl.read_parquet("data/aligned_futures_spot.parquet")
    df = df.sort('timestamp')
    
    timestamps = df['timestamp'].to_numpy()
    fut = df['futures_close'].to_numpy()
    spot = df['spot_close'].to_numpy()
    
    # Window sizes to test
    WINDOWS = [10, 15, 20, 30, 45, 60]
    
    results = []
    
    for window in WINDOWS:
        print(f"\nTesting Window: {window} mins...")
        
        trades = run_backtest_with_window(fut, spot, timestamps, window)
        
        if len(trades) == 0:
            print(f"  No trades!")
            continue
        
        df_trades = pd.DataFrame(trades)
        
        total_pnl = df_trades['pnl_bps'].sum()
        avg_pnl = df_trades['pnl_bps'].mean()
        win_rate = (df_trades['pnl_bps'] > 0).mean()
        n_trades = len(df_trades)
        
        sharpe = avg_pnl / df_trades['pnl_bps'].std() * np.sqrt(252 * 24) if df_trades['pnl_bps'].std() > 0 else 0
        
        results.append({
            'Window': window,
            'Trades': n_trades,
            'Win Rate': f"{win_rate:.1%}",
            'Avg PnL': f"{avg_pnl:.2f}",
            'Total PnL': f"{total_pnl:.0f}",
            'Sharpe': f"{sharpe:.2f}"
        })
        
        print(f"  Trades: {n_trades}, WR: {win_rate:.1%}, PnL: {total_pnl:.0f} bps")
    
    print("\n=== SUMMARY ===")
    print(pd.DataFrame(results).to_string(index=False))
    
    # Find best
    if results:
        best = max(results, key=lambda x: float(x['Total PnL'].replace(',', '')))
        print(f"\n✅ Best Window: {best['Window']} mins with {best['Total PnL']} bps")


if __name__ == '__main__':
    main()
