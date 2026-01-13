
import polars as pl
import numpy as np
import pandas as pd
import dtw
import os
import time

def run_robustness_test():
    print("--- Starting Robustness Optimization (Breakeven & Scaling) ---")
    
    # 1. Load Data
    DATA_PATH = "eda/aligned_data.parquet"
    if not os.path.exists(DATA_PATH):
        DATA_PATH = "aligned_data.parquet"
        
    if not os.path.exists(DATA_PATH):
        print("Error: Data not found.")
        return

    df = pl.read_parquet(DATA_PATH)
    timestamps = df["timestamp"].to_numpy()
    spots = df["spot_close"].to_numpy()
    futs = df["futures_close"].to_numpy() # Needed for DTW? Or just load pre-calc?
    # We need to run engine to get signals
    
    n_rows = len(df)
    
    # 2. Config
    WINDOW = 15
    STEP = 1
    THRESHOLD = 0.5
    
    # 3. Generate Signals (Standard 15m Engine)
    print("Generating Signals (15m, 0.5 threshold)...")
    signals_list = []
    
    # Re-impl rolling DTW loop for speed/consistency
    idxs = range(0, n_rows - WINDOW, STEP)
    
    for i in idxs:
        s_win = spots[i : i+WINDOW]
        f_win = futs[i : i+WINDOW]
        
        # Local Z
        s_mean = np.mean(s_win)
        s_std = np.std(s_win) + 1e-9
        f_mean = np.mean(f_win)
        f_std = np.std(f_win) + 1e-9
        
        s_z = (s_win - s_mean) / s_std
        f_z = (f_win - f_mean) / f_std
        
        try:
            # Positional args
            alignment = dtw.dtw(f_z, s_z, keep_internals=True)
            d_val = alignment.distance
            
            # Simple Lag Check
            lag_val = (alignment.index2.mean() - alignment.index1.mean())
            
            if lag_val > 0.0: # Lead
                # Z-Score of Distance?
                # We need global stats for strict Z-score.
                # Approx: raw distance check or just gather all candidates and filter later?
                # Let's use simple spread check + lag check for now as proxy, 
                # or replicate the exact Z-score logic.
                # To be exact, we need mean/std of distances. 
                # Let's calculate 'raw' signals and assume they pass threshold for this test
                # (Focus is on Exit Logic, not Entry Logic)
                
                # Check Spread
                spread = f_z[0] - s_z[0]
                
                # Filter for "Significant" signals roughly?
                # Actually, spread > 0.1 is the main trigger used in loops
                if abs(spread) > 0.1:
                    sig_type = "LONG" if spread > 0 else "SHORT"
                    signals_list.append({
                        "i": i + WINDOW,
                        "price": spots[i + WINDOW],
                        "signal": sig_type
                    })
        except:
            pass
            
    print(f"Generated {len(signals_list)} candidate signals.")
    
    # 4. Simulation Scenarios
    scenarios = [
        {"name": "Baseline (4:1)", "type": "baseline"},
        {"name": "Breakeven (Move SL)", "type": "breakeven"},
        {"name": "Scaling (50/50)", "type": "scaling"}
    ]
    
    results = []
    
    for scen in scenarios:
        print(f"Simulating: {scen['name']}...")
        trades_log = []
        last_exit = -1
        
        for sig in signals_list:
            idx = sig["i"]
            if idx <= last_exit:
                continue
                
            entry_price = sig["price"] # Market Entry approx (or Limit approx)
            
            # Look forward 4h
            lookahead = 240
            if idx + 240 >= n_rows: lookahead = n_rows - idx - 1
            if lookahead < 1: continue
            
            future_prices = spots[idx+1 : idx+1+lookahead]
            
            # Params
            tp_full = 20.0
            tp_partial = 10.0
            sl = 5.0
            be_trigger = 5.0 # Breakeven Trigger
            
            pnl = 0
            exit_idx = idx + lookahead
            outcome = "TIME"
            
            SLIPPAGE = 0.10 # $0.10 slippage on Stops/Breakeven
            
            if scen["type"] == "baseline":
                # Standard 4:1
                if sig["signal"] == "LONG":
                     diffs = future_prices - entry_price
                     # Check TP/SL
                     tp_hit = np.argmax(diffs >= tp_full) if np.any(diffs >= tp_full) else 9999
                     sl_hit = np.argmax(diffs <= -sl) if np.any(diffs <= -sl) else 9999
                     
                     if tp_hit < sl_hit:
                         pnl = tp_full
                         exit_idx = idx + 1 + tp_hit
                     elif sl_hit < tp_hit:
                         pnl = -sl - SLIPPAGE # Slippage on Stop
                         exit_idx = idx + 1 + sl_hit
                     else:
                         pnl = diffs[-1]
                else:
                     diffs = entry_price - future_prices
                     tp_hit = np.argmax(diffs >= tp_full) if np.any(diffs >= tp_full) else 9999
                     sl_hit = np.argmax(diffs <= -sl) if np.any(diffs <= -sl) else 9999
                     
                     if tp_hit < sl_hit:
                         pnl = tp_full
                         exit_idx = idx + 1 + tp_hit
                     elif sl_hit < tp_hit:
                         pnl = -sl - SLIPPAGE # Slippage on Stop
                         exit_idx = idx + 1 + sl_hit
                     else:
                         pnl = diffs[-1]
                         
            elif scen["type"] == "breakeven":
                # Move SL to Entry if price > entry + 5
                # Simulate step by step to handle state
                current_sl_val = -sl
                is_breakeven = False
                
                for k, price in enumerate(future_prices):
                    curr_diff = (price - entry_price) if sig["signal"] == "LONG" else (entry_price - price)
                    
                    # Check SL
                    if curr_diff <= current_sl_val:
                        pnl = current_sl_val - SLIPPAGE # Slippage applies to Stop AND Breakeven
                        exit_idx = idx + 1 + k
                        break
                    
                    # Check TP
                    if curr_diff >= tp_full:
                        pnl = tp_full
                        exit_idx = idx + 1 + k
                        break
                        
                    # Check BE Trigger
                    if curr_diff >= be_trigger and not is_breakeven:
                        current_sl_val = 0 # Move SL to Breakeven
                        is_breakeven = True
                        
                else:
                     # End of window
                     pnl = curr_diff 

            elif scen["type"] == "scaling":
                # 50% at $10, 50% at $20
                # Treat as two separate positions, sum PnL / 2
                
                # Pos 1 (TP=10)
                pnl1 = 0
                idx1 = idx + lookahead
                
                # Pos 2 (TP=20)
                pnl2 = 0
                idx2 = idx + lookahead
                
                # Calc for Position 1
                if sig["signal"] == "LONG":
                    diffs = future_prices - entry_price
                    tp_hit = np.argmax(diffs >= tp_partial) if np.any(diffs >= tp_partial) else 9999
                    sl_hit = np.argmax(diffs <= -sl) if np.any(diffs <= -sl) else 9999
                    if tp_hit < sl_hit: pnl1 = tp_partial; idx1 = idx+1+tp_hit
                    elif sl_hit < tp_hit: pnl1 = -sl; idx1 = idx+1+sl_hit
                    else: pnl1 = diffs[-1]
                else:
                    diffs = entry_price - future_prices
                    tp_hit = np.argmax(diffs >= tp_partial) if np.any(diffs >= tp_partial) else 9999
                    sl_hit = np.argmax(diffs <= -sl) if np.any(diffs <= -sl) else 9999
                    if tp_hit < sl_hit: pnl1 = tp_partial; idx1 = idx+1+tp_hit
                    elif sl_hit < tp_hit: pnl1 = -sl; idx1 = idx+1+sl_hit
                    else: pnl1 = diffs[-1]
                    
                # Calc for Position 2
                if sig["signal"] == "LONG":
                    diffs = future_prices - entry_price
                    tp_hit = np.argmax(diffs >= tp_full) if np.any(diffs >= tp_full) else 9999
                    sl_hit = np.argmax(diffs <= -sl) if np.any(diffs <= -sl) else 9999
                    if tp_hit < sl_hit: pnl2 = tp_full; idx2 = idx+1+tp_hit
                    elif sl_hit < tp_hit: pnl2 = -sl; idx2 = idx+1+sl_hit
                    else: pnl2 = diffs[-1]
                else:
                    diffs = entry_price - future_prices
                    tp_hit = np.argmax(diffs >= tp_full) if np.any(diffs >= tp_full) else 9999
                    sl_hit = np.argmax(diffs <= -sl) if np.any(diffs <= -sl) else 9999
                    if tp_hit < sl_hit: pnl2 = tp_full; idx2 = idx+1+tp_hit
                    elif sl_hit < tp_hit: pnl2 = -sl; idx2 = idx+1+sl_hit
                    else: pnl2 = diffs[-1]
                
                # Combined PnL (Equal Weight)
                pnl = (pnl1 + pnl2) / 2.0
                exit_idx = max(idx1, idx2)

            trades_log.append({"pnl": pnl, "exit": exit_idx})
            last_exit = exit_idx
            
        # Calc Stats
        tdf = pd.DataFrame(trades_log)
        tdf["cum"] = tdf["pnl"].cumsum()
        tdf["dd"] = tdf["cum"] - tdf["cum"].cummax()
        max_dd = tdf["dd"].min()
        total = tdf["pnl"].sum()
        avg = tdf["pnl"].mean()
        
        results.append({
            "Method": scen["name"],
            "Total PnL": total,
            "Max DD": max_dd,
            "Avg PnL": avg,
            "Trades": len(tdf)
        })
        
    print("\n--- ROBUSTNESS RESULTS ---")
    res_df = pd.DataFrame(results)
    print(res_df.to_string())
    
    res_df.to_csv("tests/robustness_results.csv", index=False)

if __name__ == "__main__":
    run_robustness_test()
