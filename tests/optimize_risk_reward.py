
import polars as pl
import numpy as np
import pandas as pd
import dtw
import os
import time

def run_risk_optimization():
    print("--- Starting Risk Ratio Optimization (15m Window) ---")
    
    # 1. Load Data
    DATA_PATH = "eda/aligned_data.parquet"
    if not os.path.exists(DATA_PATH):
        DATA_PATH = "aligned_data.parquet"
        
    if not os.path.exists(DATA_PATH):
        print(f"Error: {DATA_PATH} not found.")
        return

    df = pl.read_parquet(DATA_PATH)
    
    spot_close = df["spot_close"].to_numpy()
    fut_close = df["futures_close"].to_numpy()
    timestamps = df["timestamp"].to_numpy()
    
    # 2. Config (Production Baseline)
    WINDOW = 15
    STEP = 1
    THRESHOLD = 0.5
    
    # Ratios to Test (SL Fixed at $5, TP Varies)
    # We fix SL at $5 because that is the "Noise Floor".
    RATIOS = [
        {"TP": 5,  "SL": 5, "Label": "1:1 ($5/$5)"},
        {"TP": 7.5,"SL": 5, "Label": "1.5:1 ($7.5/$5)"},
        {"TP": 10, "SL": 5, "Label": "2:1 ($10/$5)"},
        {"TP": 12.5,"SL": 5, "Label": "2.5:1 ($12.5/$5)"},
        {"TP": 15, "SL": 5, "Label": "3:1 ($15/$5)"},
        {"TP": 20, "SL": 5, "Label": "4:1 ($20/$5)"},
        {"TP": 25, "SL": 5, "Label": "5:1 ($25/$5)"},
        {"TP": 30, "SL": 5, "Label": "6:1 ($30/$5)"}
    ]
    
    print("1. Running Rolling DTW Engine (15m)...")
    signals_log = []
    n_samples = len(spot_close)
    idxs = range(0, n_samples - WINDOW, STEP)
    
    # Optimization: Use previous logic
    for i in idxs:
        s_win = spot_close[i : i+WINDOW]
        f_win = fut_close[i : i+WINDOW]
        
        s_mean = np.mean(s_win)
        s_std = np.std(s_win) + 1e-9
        f_mean = np.mean(f_win)
        f_std = np.std(f_win) + 1e-9
        
        s_win_z = (s_win - s_mean) / s_std
        f_win_z = (f_win - f_mean) / f_std
        
        try:
            alignment = dtw.dtw(f_win_z, s_win_z, keep_internals=True)
            d_val = alignment.distance
            
            # Use raw distance check for speed/simplicity or calc Z?
            # Let's calc Z-score of dist post-loop?
            # Or just save raw and normalize later.
            
            lag_val = (alignment.index2.mean() - alignment.index1.mean())
            
            if lag_val > 0: 
                spread = f_win_z[0] - s_win_z[0]
                signals_log.append({
                    "idx": i + WINDOW,
                    "dtw_dist": d_val,
                    "lag": lag_val,
                    "spread_z": spread,
                    "price_idx": i + WINDOW
                })
        except:
             pass

    if not signals_log:
        return

    sig_df = pd.DataFrame(signals_log)
    sig_df["dtw_z"] = (sig_df["dtw_dist"] - sig_df["dtw_dist"].mean()) / sig_df["dtw_dist"].std()
    
    # Filter for Threshold
    subset = sig_df[sig_df["dtw_z"] > THRESHOLD]
    print(f"Signals Found: {len(subset)}")
    
    # 2. Simulation Loop
    results = []
    
    for ratio in RATIOS:
        tp = ratio["TP"]
        sl = ratio["SL"]
        
        trades = []
        last_exit_idx = -1
        
        for _, row in subset.iterrows():
            idx = int(row["price_idx"])
            
            if idx <= last_exit_idx:
                continue
                
            entry_price = spot_close[idx] 
            
            # Direction
            signal_type = "NEUTRAL"
            if row["spread_z"] > 0.1: signal_type = "LONG"
            elif row["spread_z"] < -0.1: signal_type = "SHORT"
            else: continue
            
            # Future Prices
            future_prices = spot_close[idx+1 : idx+241] # 4h max
            if len(future_prices) == 0: continue
            
            exit_pnl = 0
            
            if signal_type == "LONG":
                pnls = future_prices - entry_price
                tp_mask = pnls >= tp
                sl_mask = pnls <= -sl
                
                first_tp = np.argmax(tp_mask) if np.any(tp_mask) else 9999
                first_sl = np.argmax(sl_mask) if np.any(sl_mask) else 9999
                
                if first_tp < first_sl:
                    exit_pnl = tp
                    last_exit_idx = idx + 1 + first_tp
                elif first_sl < first_tp:
                    exit_pnl = -sl
                    last_exit_idx = idx + 1 + first_sl
                else:
                    exit_pnl = pnls[-1]
                    last_exit_idx = idx + 240
                    
            elif signal_type == "SHORT":
                pnls = entry_price - future_prices
                tp_mask = pnls >= tp
                sl_mask = pnls <= -sl
                
                first_tp = np.argmax(tp_mask) if np.any(tp_mask) else 9999
                first_sl = np.argmax(sl_mask) if np.any(sl_mask) else 9999
                
                if first_tp < first_sl:
                    exit_pnl = tp
                    last_exit_idx = idx + 1 + first_tp
                elif first_sl < first_tp:
                    exit_pnl = -sl
                    last_exit_idx = idx + 1 + first_sl
                else:
                    exit_pnl = pnls[-1]
                    last_exit_idx = idx + 240

            trades.append(exit_pnl)
            
        if trades:
            trades_arr = np.array(trades)
            count = len(trades)
            wins = np.sum(trades_arr > 0)
            win_rate = wins / count
            avg_pnl = np.mean(trades_arr)
            
            results.append({
                "Ratio": ratio["Label"],
                "WinRate": win_rate,
                "Trades": count,
                "AvgPnL": avg_pnl,
                "TotalPnL": np.sum(trades_arr)
            })
            
    res_df = pd.DataFrame(results)
    res_df = res_df.sort_values("AvgPnL", ascending=False)
    
    print("\n--- RISK RATIO OPTIMIZATION ---")
    print(res_df.to_string())
    res_df.to_csv("tests/risk_optimization_results.csv", index=False)

if __name__ == "__main__":
    run_risk_optimization()
