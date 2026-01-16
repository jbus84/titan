"""
DTW MOMENTUM Test (After Dislocation)
======================================
New Hypothesis: When a dislocation STARTS, trade WITH the direction
of the lag (momentum), not against it (reversion).

If futures leads (lag > 0), bet that FUTURES will CONTINUE to lead.
This means SHORT spot (it will fall further behind).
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


def run_momentum_backtest(aligned_path, asset_name, window_size=30):
    print(f"\n=== MOMENTUM Backtest: {asset_name} (Window={window_size}m) ===")
    
    df = pl.read_parquet(aligned_path)
    df = df.sort('timestamp')
    
    timestamps = df['timestamp'].to_numpy()
    fut = df['futures_close'].to_numpy()
    spot = df['spot_close'].to_numpy()
    
    # Parameters
    lag_threshold = window_size * 0.15  # Entry threshold
    max_hold = 30
    cost_bps = 1.0
    min_gap = max(30, window_size)
    
    trades = []
    last_trade_idx = -min_gap
    
    for i in tqdm(range(window_size, len(fut) - max_hold, 5)):
        
        if i - last_trade_idx < min_gap:
            continue
        
        current_lag = compute_dtw_lag(fut[i-window_size:i], spot[i-window_size:i])
        
        if np.isnan(current_lag) or abs(current_lag) < lag_threshold:
            continue
        
        # MOMENTUM LOGIC (INVERTED from reversion!)
        # If futures leads (lag > 0): SHORT spot (bet it goes DOWN)
        # If spot leads (lag < 0): LONG spot (bet it goes UP)
        direction = -1 if current_lag > 0 else 1  # INVERTED!
        
        entry_idx = i
        entry_price = spot[i]
        
        # Simple timeout exit (no reversion check for momentum)
        exit_idx = min(entry_idx + max_hold, len(spot) - 1)
        exit_price = spot[exit_idx]
        
        pnl_bps = (exit_price / entry_price - 1) * 10000 * direction
        pnl_bps -= cost_bps
        
        trades.append({
            'pnl_bps': pnl_bps,
            'direction': direction,
        })
        
        last_trade_idx = i
    
    if len(trades) == 0:
        print("No trades!")
        return 0
    
    df_trades = pd.DataFrame(trades)
    
    total_pnl = df_trades['pnl_bps'].sum()
    avg_pnl = df_trades['pnl_bps'].mean()
    win_rate = (df_trades['pnl_bps'] > 0).mean()
    sharpe = avg_pnl / df_trades['pnl_bps'].std() * np.sqrt(252 * 24) if df_trades['pnl_bps'].std() > 0 else 0
    
    print(f"Trades: {len(df_trades)}, WR: {win_rate:.1%}, PnL: {total_pnl:.0f} bps, Sharpe: {sharpe:.2f}")
    
    return total_pnl


def main():
    print("=== MOMENTUM vs REVERSION Comparison ===")
    print("(Trading WITH the dislocation instead of against it)\n")
    
    # Test on Gold with different windows
    windows = [15, 30, 45, 60]
    
    results = []
    for w in windows:
        pnl = run_momentum_backtest("data/aligned_futures_spot.parquet", "Gold", window_size=w)
        results.append({'Window': w, 'PnL': pnl})
    
    print("\n=== MOMENTUM SUMMARY ===")
    for r in results:
        status = "✅ PROFIT" if r['PnL'] > 0 else "❌ LOSS"
        print(f"  Window {r['Window']}m: {r['PnL']:.0f} bps {status}")


if __name__ == '__main__':
    main()
