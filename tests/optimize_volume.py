
import polars as pl
import numpy as np
import pandas as pd
import dtw
import os
import time

def run_optimization():
    print("--- Starting Volume Optimization Grid Search ---")
    
    # 1. Load Data
    DATA_PATH = "eda/aligned_data.parquet"
    if not os.path.exists(DATA_PATH):
        DATA_PATH = "aligned_data.parquet"
        
    if not os.path.exists(DATA_PATH):
        print(f"Error: {DATA_PATH} not found.")
        return

    df = pl.read_parquet(DATA_PATH)
    # df = df.head(100000) # Optional: Limit for quicker testing if needed
    
    spot_close = df["spot_close"].to_numpy()
    fut_close = df["futures_close"].to_numpy()
    timestamps = df["timestamp"].to_numpy()
    
    # 2. Define Grid
    WINDOWS = [5, 10, 15] 
    STEPS = [1]
    THRESHOLDS = [0.5] # Fixed based on previous analysis, can expand if needed
    
    results = []

    for window in WINDOWS:
        for step in STEPS:
            print(f"\nTesting Config: Window={window}, Step={step} ...")
            start_time = time.time()
            
            # --- Rolling DTW ---
            distances = []
            times_idx = []
            
            # We can't vectorize dtw easily, so we loop.
            # Optimization: Pre-allocate or just use list append (fast enough for 300k rows with step)
            
            n_samples = len(spot_close)
            
            if n_samples <= window:
                continue

            # Run Rolling DTW
            # NOTE: We assume Local Z-Score Normalization inside the loop as established
            
            # To speed up, we might strictly filter windows? No, must calc dtw.
            # But we can optimize by only accumulating times/distances
            
            idxs = range(0, n_samples - window, step)
            
            for i in idxs:
                s_win = spot_close[i : i+window]
                f_win = fut_close[i : i+window]
                
                # Local Z
                s_mean = np.mean(s_win)
                s_std = np.std(s_win) + 1e-9
                f_mean = np.mean(f_win)
                f_std = np.std(f_win) + 1e-9
                
                s_win_z = (s_win - s_mean) / s_std
                f_win_z = (f_win - f_mean) / f_std
                
                try:
                    # distance_only=True is faster
                    d = dtw.dtw(s_win_z, f_win_z, distance_only=True).distance
                    distances.append(d)
                    times_idx.append(i + window // 2)
                except:
                    pass
            
            # --- Result Processing ---
            if not distances:
                continue
                
            dtw_dist = np.array(distances)
            
            # Z-Score the DTW Distances (Global for Regime Detection)
            dtw_mean = np.mean(dtw_dist)
            dtw_std = np.std(dtw_dist) + 1e-9
            dtw_z = (dtw_dist - dtw_mean) / dtw_std
            
            # Create DF for Event Filtering
            res_df = pd.DataFrame({
                "timestamp": timestamps[times_idx],
                "dtw_z": dtw_z,
                "orig_idx": times_idx
            })
            
            # --- Event Extraction ---
            # Threshold 0.5
            res_df["regime"] = res_df["dtw_z"].apply(lambda x: "B" if x > 0.5 else "A")
            regime_b = res_df[res_df["regime"] == "B"]
            
            if regime_b.empty:
                results.append({
                    "window": window, "step": step, "events": 0, "trades_per_day": 0, 
                    "win_rate": 0, "avg_pnl": 0, "total_profit": 0
                })
                continue
                
            # Grouping
            # Convert timestamp to index for simple diff check? 
            # Or use time diff.
            regime_b["group"] = (regime_b["timestamp"].diff().dt.total_seconds() > (step * 60 * 2)).cumsum()
            
            events = []
            
            # Process Events
            # We need to compute Lag for each event to filter Futures Lead
            
            valid_trades = []
            
            grouped = regime_b.groupby("group")
            
            for _, grp in grouped:
                # Get the window corresponding to the PEAK distance in this event?
                # Or average?
                # Using the MAX distance window as representative
                max_row = grp.loc[grp["dtw_z"].idxmax()]
                center_idx = max_row["orig_idx"]
                
                # Re-extract window to compute Lag
                # Need start index. center_idx = i + window//2 => i = center_idx - window//2
                i_start = int(center_idx - window // 2)
                if i_start < 0 or i_start + window > len(spot_close):
                    continue
                    
                s_win = spot_close[i_start : i_start+window]
                f_win = fut_close[i_start : i_start+window]
                
                s_mean = np.mean(s_win)
                s_std = np.std(s_win) + 1e-9
                f_mean = np.mean(f_win)
                f_std = np.std(f_win) + 1e-9
                
                s_z = (s_win - s_mean) / s_std
                f_z = (f_win - f_mean) / f_std
                
                # Full DTW for Lag
                alignment = dtw.dtw(f_z, s_z, keep_internals=True)
                # s_z is index2, f_z is index1.
                # Positive Lag => Spot Index > Fut Index => Futures Lead
                lag = (alignment.index2.mean() - alignment.index1.mean())
                
                if lag > 0:
                    # TRADEABLE EVENT (Futures Lead)
                    # Simulate Trend Trade
                    # Entry: Start of Event (approx) -> grp.timestamp.min()
                    # Exit: End of Event -> grp.timestamp.max()
                    
                    # For simplicity in this grid search, we use the window price delta
                    # Direction: If F > S => Long, else Short
                    # Check initial spread
                    spread = f_z[0] - s_z[0]
                    direction = 1 if spread > 0 else -1
                    
                    p_start = s_win[0]
                    p_end = s_win[-1]
                    
                    pnl = (p_end - p_start) * direction
                    valid_trades.append(pnl)
            
            count = len(valid_trades)
            if count > 0:
                valid_trades = np.array(valid_trades)
                avg_pnl = np.mean(valid_trades)
                win_rate = np.sum(valid_trades > 0) / count
                total_profit = np.sum(valid_trades)
                trades_per_day = count / 356.0 # Approx 1 year
            else:
                avg_pnl = 0
                win_rate = 0
                total_profit = 0
                trades_per_day = 0
            
            elapsed = time.time() - start_time
            print(f"  -> Events: {len(grouped)}, Trades: {count}, Rate: {trades_per_day:.2f}/day, PnL: ${avg_pnl:.2f}, WR: {win_rate:.1%} ({elapsed:.1f}s)")
            
            results.append({
                "window": window,
                "step": step,
                "events": len(grouped),
                "trades": count,
                "trades_per_day": trades_per_day,
                "win_rate": win_rate,
                "avg_pnl": avg_pnl,
                "total_profit": total_profit
            })
            
    # --- Summary ---
    res_summary = pd.DataFrame(results)
    res_summary = res_summary.sort_values("total_profit", ascending=False)
    
    print("\n\n--- OPTIMIZATION RESULTS ---")
    print(res_summary.to_string())
    
    # Save
    res_summary.to_csv("tests/volume_optimization_results.csv", index=False)
    print("Results saved to tests/volume_optimization_results.csv")

if __name__ == "__main__":
    run_optimization()
