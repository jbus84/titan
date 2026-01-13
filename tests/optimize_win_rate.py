
import polars as pl
import numpy as np
import pandas as pd
import dtw
import os
import time

def run_win_rate_optimization():
    print("--- Starting Win Rate Optimization (10m Window) ---")
    
    # 1. Load Data
    DATA_PATH = "eda/aligned_data.parquet"
    if not os.path.exists(DATA_PATH):
        DATA_PATH = "aligned_data.parquet"
        
    if not os.path.exists(DATA_PATH):
        print(f"Error: {DATA_PATH} not found.")
        return

    df = pl.read_parquet(DATA_PATH)
    # df = df.tail(100000) # Optional subset for speed
    
    spot_close = df["spot_close"].to_numpy()
    fut_close = df["futures_close"].to_numpy()
    timestamps = df["timestamp"].to_numpy()
    
    # 2. Config Ground Truth
    WINDOW = 10
    STEP = 1
    
    # Grid Parameters
    THRESHOLDS = [0.5, 0.6, 0.7, 0.8]
    LAGS = [0.0, 0.5, 1.0]
    RISK_RATIOS = [
        {"TP": 10, "SL": 5, "Label": "2:1"},
        {"TP": 5,  "SL": 5, "Label": "1:1"},
        {"TP": 3,  "SL": 3, "Label": "Scalp"}
    ]
    
    # Pre-calculate DTW Loop once (expensive part)
    # We store valid signals (ts, signal_type, lag, spread_z) for the base threshold (0.5)
    # Then filter in the grid loop.
    
    print("1. Running Rolling DTW Engine...")
    signals_log = []
    
    n_samples = len(spot_close)
    idxs = range(0, n_samples - WINDOW, STEP)
    
    for i in idxs:
        s_win = spot_close[i : i+WINDOW]
        f_win = fut_close[i : i+WINDOW]
        
        # Local Z
        s_mean = np.mean(s_win)
        s_std = np.std(s_win) + 1e-9
        f_mean = np.mean(f_win)
        f_std = np.std(f_win) + 1e-9
        
        s_win_z = (s_win - s_mean) / s_std
        f_win_z = (f_win - f_mean) / f_std
        
        try:
            # We need full DTW for Lag
            # Use positional args: dtw(query, reference, ...)
            alignment = dtw.dtw(f_win_z, s_win_z, keep_internals=True)
            # Actually dtw.dtw call signature: dtw(x, y, ...)
            # x is query, y is reference.
            # alignment = dtw.dtw(f_win_z, s_win_z, keep_internals=True)
            # Just use default call.
             
            # Standard package dtw-python: dtw(x, y, dist_method, step_pattern, window_type, open_end, keep_internals, distance_only, ...)
            # We just used `dtw.dtw(x, y, distance_only=True)` effectively before.
            # Here we need lag, so `keep_internals=True` implied or default.
            
            # Replicating signal.py logic manually for speed/control
            # wait, signal.py uses `dtw.dtw(f_z, s_z, keep_internals=True)`.
            # Let's execute that.
            
            d_val = alignment.distance
            
            # Normalize distance? 
            # In optim script before we did Z-score of distance.
            # But simpler trigger is raw dist > threshold? 
            # Backtest used Z-Score of dist.
            # Let's compute raw distance first.
            
            # Wait, creating 300k dtw objects is slow.
            # We only need it if candidate?
            # Optimization: filter by correlation/euclidean first?
            # No, assume full scan.
            
            lag_val = (alignment.index2.mean() - alignment.index1.mean())
            
            if lag_val > 0: # Only care about Futures Lead
                spread = f_win_z[0] - s_win_z[0] # Approximate Basis
                
                # Store potential signal
                signals_log.append({
                    "idx": i + WINDOW,
                    "ts": timestamps[i + WINDOW],
                    "dtw_dist": d_val, # Need to Z-score later
                    "lag": lag_val,
                    "spread_z": spread,
                    "price_idx": i + WINDOW # Index to start trade simulation
                })
        except:
             pass

    if not signals_log:
        print("No signals found.")
        return

    sig_df = pd.DataFrame(signals_log)
    
    # Z-Score the DTW Distances
    sig_df["dtw_z"] = (sig_df["dtw_dist"] - sig_df["dtw_dist"].mean()) / sig_df["dtw_dist"].std()
    
    print(f"Base Signals Found: {len(sig_df)}")
    
    # 2. Grid Search Simulation
    print("2. Running Grid Search...")
    
    results = []
    
    # Cache close prices for fast lookup in simulation
    close_prices = spot_close
    
    for thresh in THRESHOLDS:
        # Filter Regime B
        subset = sig_df[sig_df["dtw_z"] > thresh]
        
        for min_lag in LAGS:
            # Filter Lag
            sub_lag = subset[subset["lag"] >= min_lag]
            
            if sub_lag.empty:
                continue
                
            # Grouping Events (Prevent overlapping signals triggers)
            # Simple approach: If trade active, ignore new signal.
            # This requires sequential simulation.
            
            for risk in RISK_RATIOS:
                tp = risk["TP"]
                sl = risk["SL"]
                
                # Simulation Loop
                trades = []
                last_exit_idx = -1
                
                # Iterate chronological signals
                # sub_lag is already sorted by idx
                
                for _, row in sub_lag.iterrows():
                    idx = int(row["price_idx"])
                    
                    if idx <= last_exit_idx:
                        continue # Skip if in trade
                        
                    # Entry
                    # LONG if spread > 0.1, SHORT if spread < -0.1
                    signal_type = "NEUTRAL"
                    if row["spread_z"] > 0.1: 
                        signal_type = "LONG"
                    elif row["spread_z"] < -0.1:
                        signal_type = "SHORT"
                    else:
                        continue
                        
                    entry_price = close_prices[idx] # Approx fill at close
                    
                    # Sim Forward
                    # Max lookahead? 2 hours? Or until TP/SL?
                    # Let's say max 4 hours (240 mins)
                    
                    exit_pnl = 0
                    outcome = "FLAT"
                    
                    future_prices = close_prices[idx+1 : idx+241]
                    
                    if len(future_prices) == 0:
                        continue
                        
                    if signal_type == "LONG":
                        # Check Max/Min
                        # Ideally iterate. Vectorized check:
                        
                        pnls = future_prices - entry_price
                        # Find first hit of TP or SL
                        
                        # TP Hit Mask
                        tp_mask = pnls >= tp
                        sl_mask = pnls <= -sl
                        
                        first_tp = np.argmax(tp_mask) if np.any(tp_mask) else 9999
                        first_sl = np.argmax(sl_mask) if np.any(sl_mask) else 9999
                        
                        if first_tp == 9999 and first_sl == 9999:
                            # Close at end
                            exit_pnl = pnls[-1]
                            last_exit_idx = idx + 240
                        elif first_tp < first_sl:
                            exit_pnl = tp
                            outcome = "WIN"
                            last_exit_idx = idx + 1 + first_tp
                        else:
                            exit_pnl = -sl
                            outcome = "LOSS"
                            last_exit_idx = idx + 1 + first_sl
                            
                    elif signal_type == "SHORT":
                        pnls = entry_price - future_prices
                        
                        tp_mask = pnls >= tp
                        sl_mask = pnls <= -sl
                        
                        first_tp = np.argmax(tp_mask) if np.any(tp_mask) else 9999
                        first_sl = np.argmax(sl_mask) if np.any(sl_mask) else 9999
                        
                        if first_tp == 9999 and first_sl == 9999:
                            exit_pnl = pnls[-1]
                            last_exit_idx = idx + 240
                        elif first_tp < first_sl:
                            exit_pnl = tp
                            outcome = "WIN"
                            last_exit_idx = idx + 1 + first_tp
                        else:
                            exit_pnl = -sl
                            outcome = "LOSS"
                            last_exit_idx = idx + 1 + first_sl
                            
                    trades.append(exit_pnl)
                
                # Stats
                if trades:
                    trades_arr = np.array(trades)
                    count = len(trades)
                    wins = np.sum(trades_arr > 0)
                    win_rate = wins / count
                    avg_pnl = np.mean(trades_arr)
                    daily_vol = count / 355.0
                    
                    results.append({
                        "Thresh": thresh,
                        "MinLag": min_lag,
                        "Risk": risk["Label"],
                        "WinRate": win_rate,
                        "Trades/Day": daily_vol,
                        "AvgPnL": avg_pnl,
                        "TotalPnL": np.sum(trades_arr)
                    })
                    
    # 3. Output
    res_df = pd.DataFrame(results)
    if res_df.empty:
        print("No trades generated in grid.")
        return
        
    res_df = res_df.sort_values("WinRate", ascending=False)
    
    print("\n--- OPTIMIZATION RESULTS (Top 20 by Win Rate) ---")
    print(res_df.head(20).to_string())
    
    res_df.to_csv("tests/win_rate_optimization_results.csv", index=False)
    print("Results saved to tests/win_rate_optimization_results.csv")

if __name__ == "__main__":
    run_win_rate_optimization()
