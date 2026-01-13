
import polars as pl
import numpy as np
import pandas as pd
import dtw
import os
import time
import matplotlib.pyplot as plt

def run_stress_test():
    print("--- Starting Strategy Stress Test (Window=15, Step=1) ---")
    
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
    
    # Optimized Params
    window = 15
    step = 1
    
    print(f"Dataset Size: {len(df)}")
    print("Running Rolling DTW (this may take a moment)...")
    start_time = time.time()
    
    distances = []
    times_idx = []
    n_samples = len(spot_close)
    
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
            d = dtw.dtw(s_win_z, f_win_z, distance_only=True).distance
            distances.append(d)
            times_idx.append(i + window // 2)
        except:
            pass
            
    # Process Results
    dtw_dist = np.array(distances)
    dtw_mean = np.mean(dtw_dist)
    dtw_std = np.std(dtw_dist) + 1e-9
    dtw_z = (dtw_dist - dtw_mean) / dtw_std
    
    res_df = pd.DataFrame({
        "timestamp": timestamps[times_idx],
        "dtw_z": dtw_z,
        "orig_idx": times_idx
    })
    
    # Event Extraction
    res_df["regime"] = res_df["dtw_z"].apply(lambda x: "B" if x > 0.5 else "A")
    regime_b = res_df[res_df["regime"] == "B"]
    
    if regime_b.empty:
        print("No events found.")
        return
        
    regime_b["group"] = (regime_b["timestamp"].diff().dt.total_seconds() > (step * 60 * 2)).cumsum()
    
    trades = []
    
    grouped = regime_b.groupby("group")
    
    print(f"Events Identified: {len(grouped)}. Filtering for Futures Lead...")
    
    for _, grp in grouped:
        max_row = grp.loc[grp["dtw_z"].idxmax()]
        center_idx = max_row["orig_idx"]
        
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
        
        alignment = dtw.dtw(f_z, s_z, keep_internals=True)
        lag = (alignment.index2.mean() - alignment.index1.mean())
        
        if lag > 0: # Futures Lead
            spread = f_z[0] - s_z[0]
            direction = 1 if spread > 0 else -1
            
            p_start = s_win[0]
            p_end = s_win[-1]
            pnl = (p_end - p_start) * direction
            
            ts = grp["timestamp"].min()
            
            trades.append({
                "timestamp": ts,
                "pnl": pnl,
                "hour": ts.hour
            })
            
    trades_df = pd.DataFrame(trades)
    print(f"Tradeable Events (Futures Lead): {len(trades_df)}")
    
    if trades_df.empty:
        return

    # --- 1. Slippage Sensitivity Analysis ---
    print("\n--- 1. Slippage Sensitivity Analysis ---")
    costs = np.arange(0.00, 1.05, 0.05)
    sensitivity = []
    
    breakeven_cost = 0.0
    
    for c in costs:
        net_pnls = trades_df["pnl"] - c
        total = net_pnls.sum()
        win_rate = (net_pnls > 0).mean()
        sensitivity.append({"cost": c, "total_pnl": total, "win_rate": win_rate})
        
        if total > 0:
            breakeven_cost = c
            
    sens_df = pd.DataFrame(sensitivity)
    print(sens_df.to_string())
    print(f"\nCRITICAL: Strategy breaks even at Cost <= ${breakeven_cost:.2f}")
    
    # --- 2. Drawdown Analysis (at $0.10 Cost) ---
    print("\n--- 2. Drawdown Analysis (Cost = $0.10) ---")
    cost_basis = 0.10
    trades_df["net_pnl"] = trades_df["pnl"] - cost_basis
    trades_df["equity"] = trades_df["net_pnl"].cumsum()
    trades_df["peak"] = trades_df["equity"].cummax()
    trades_df["drawdown"] = trades_df["equity"] - trades_df["peak"]
    
    max_dd = trades_df["drawdown"].min()
    current_equity = trades_df["equity"].iloc[-1]
    
    # Consecutive Losses
    trades_df["is_loss"] = trades_df["net_pnl"] < 0
    # Group consecutive Trues
    grp_loss = (trades_df["is_loss"] != trades_df["is_loss"].shift()).cumsum()
    streaks = trades_df[trades_df["is_loss"]].groupby(grp_loss).size()
    max_losing_streak = streaks.max() if not streaks.empty else 0
    
    print(f"Total Equity (1 Lot): ${current_equity * 100:.2f}")
    print(f"Max Drawdown (Raw): ${max_dd:.2f}")
    print(f"Max Drawdown (1 Lot): ${max_dd * 100:.2f}")
    print(f"Max Consecutive Losses: {max_losing_streak}")
    
    # --- 3. Session Analysis ---
    print("\n--- 3. Session Analysis (Hourly Performance) ---")
    hourly = trades_df.groupby("hour")["net_pnl"].agg(["count", "sum", "mean"]).reset_index()
    hourly["win_rate"] = trades_df.groupby("hour")["net_pnl"].apply(lambda x: (x>0).mean()).values
    hourly = hourly.rename(columns={"sum": "total_pnl", "mean": "avg_pnl"})
    
    print(hourly.sort_values("total_pnl").to_string())
    
    # Identify Toxic Hours
    toxic = hourly[hourly["total_pnl"] < 0]
    if not toxic.empty:
        print("\nWARNING: The following hours have NEGATIVE Expectancy:")
        print(toxic)
    else:
        print("\nAll hours contribute positively.")

    # Save
    trades_df.to_csv("tests/stress_test_trades.csv", index=False)
    print("\nTrade log saved to tests/stress_test_trades.csv")

if __name__ == "__main__":
    run_stress_test()
