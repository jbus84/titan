
import polars as pl
import pandas as pd
import numpy as np
import os
import time
from src.signal import SignalEngine
from src.config import WINDOW_SIZE, STEP, TAKE_PROFIT, STOP_LOSS, Z_SCORE_THRESHOLD


def run_comparative_backtest():
    print("--- Starting Comparative Backtest (3:1 vs 4:1 vs 5:1) ---")
    
    # 1. Load Data
    DATA_PATH = "eda/aligned_data.parquet"
    if not os.path.exists(DATA_PATH):
        DATA_PATH = "aligned_data.parquet"
    
    if not os.path.exists(DATA_PATH):
        print("Data not found.")
        return
        
    df = pl.read_parquet(DATA_PATH)
    timestamps = df["timestamp"].to_numpy()
    spots = df["spot_close"].to_numpy()
    futs = df["futures_close"].to_numpy()
    n_rows = len(df)
    
    # 2. Config
    CONFIGS = [
        {"TP": 15.0, "SL": 5.0, "Label": "3:1 ($15)"},
        {"TP": 20.0, "SL": 5.0, "Label": "4:1 ($20)"},
        {"TP": 25.0, "SL": 5.0, "Label": "5:1 ($25)"}
    ]
    
    # 3. Engine (Shared)
    engine = SignalEngine(window_size=WINDOW_SIZE)
    # To save time, we can pre-generate signals once? 
    # The Engine is stateful but identical for all risk profiles (Signal is same).
    # Let's pre-gen signals.
    
    print("Generating Signals...")
    signals_list = []
    
    # Re-use engine logic or assume engine is correct. 
    # For speed in this specific script, we can loop once and store signals.
    
    # Optimization: Iterate rows once to get all signals
    for i in range(n_rows):
        ts = pd.Timestamp(timestamps[i]).tz_localize("UTC") if pd.Timestamp(timestamps[i]).tzinfo is None else pd.Timestamp(timestamps[i])
        sig = engine.update(ts, spots[i], futs[i])
        if sig and sig["signal"] != "NEUTRAL":
            # Store Signal Index to restart trade sim
            signals_list.append({
                "i": i,
                "ts": ts,
                "signal": sig["signal"],
                "price": spots[i] # Market Order assumption for Signal Price baseline? 
                                  # Or use Limit estimation? 
                                  # Logic: Limit Entry @ Bid/Ask.
                # Calc Bid/Ask
            })
            
    print(f"Generated {len(signals_list)} signals.")
    
    results = []
    
    for cfg in CONFIGS:
        tp = cfg["TP"]
        sl = cfg["SL"]
        label = cfg["Label"]
        
        print(f"Simulating {label}...")
        
        trades_log = []
        active_trade = None
        
        # We process signals chronologically
        # We need to look up price data from signal index onwards
        
        last_exit_idx = -1
        
        for sig_obj in signals_list:
            idx = sig_obj["i"]
            
            if idx <= last_exit_idx:
                continue
                
            # Entry Logic (Limit Logic assumption: Fill at Bid/Ask)
            # Bid = Spot - 0.25, Ask = Spot + 0.25
            spot_price = sig_obj["price"]
            
            entry_price = 0
            if sig_obj["signal"] == "LONG":
                entry_price = spot_price - 0.25
            else:
                entry_price = spot_price + 0.25
                
            # Simulation
            # Look forward max 4 hours (240 mins)
            # We need to iterate bars from idx+1
            
            # Vectorized Check for Speed
            # Slice next 240 prices
            lookahead = 240
            if idx + lookahead >= n_rows:
                lookahead = n_rows - idx - 1
            
            if lookahead <= 0: break
            
            future_prices = spots[idx+1 : idx+1+lookahead]
            
            pnl = 0
            exit_idx = idx + lookahead
            outcome = "FLAT"
            
            if sig_obj["signal"] == "LONG":
                diffs = future_prices - entry_price
                # Check High/Low? We only have close here (conservative)
                
                tp_mask = diffs >= tp
                sl_mask = diffs <= -sl
                
                first_tp = np.argmax(tp_mask) if np.any(tp_mask) else 9999
                first_sl = np.argmax(sl_mask) if np.any(sl_mask) else 9999
                
                if first_tp < first_sl:
                    pnl = tp
                    outcome = "WIN"
                    exit_idx = idx + 1 + first_tp
                elif first_sl < first_tp:
                    pnl = -sl
                    outcome = "LOSS"
                    exit_idx = idx + 1 + first_sl
                else:
                    pnl = diffs[-1] # Close at end
                    outcome = "TIME"
                    
            elif sig_obj["signal"] == "SHORT":
                diffs = entry_price - future_prices
                
                tp_mask = diffs >= tp
                sl_mask = diffs <= -sl
                
                first_tp = np.argmax(tp_mask) if np.any(tp_mask) else 9999
                first_sl = np.argmax(sl_mask) if np.any(sl_mask) else 9999
                
                if first_tp < first_sl:
                    pnl = tp
                    outcome = "WIN"
                    exit_idx = idx + 1 + first_tp
                elif first_sl < first_tp:
                    pnl = -sl
                    outcome = "LOSS"
                    exit_idx = idx + 1 + first_sl
                else:
                    pnl = diffs[-1]
                    outcome = "TIME"
            
            trades_log.append({
                "pnl": pnl,
                "outcome": outcome,
                "exit_time": idx # approx
            })
            last_exit_idx = exit_idx
            
        # Analysis
        if not trades_log:
            continue
            
        tdf = pd.DataFrame(trades_log)
        tdf["cum_pnl"] = tdf["pnl"].cumsum()
        tdf["peak"] = tdf["cum_pnl"].cummax()
        tdf["drawdown"] = tdf["cum_pnl"] - tdf["peak"]
        
        max_dd = tdf["drawdown"].min()
        total_pnl = tdf["pnl"].sum()
        win_rate = len(tdf[tdf["pnl"] > 0]) / len(tdf)
        avg_pnl = tdf["pnl"].mean()
        
        results.append({
            "Label": label,
            "Win Rate": f"{win_rate:.1%}",
            "Avg PnL": f"${avg_pnl:.2f}",
            "Total PnL": f"${total_pnl:.2f}",
            "Max DD": f"${max_dd:.2f}",
            "Trades": len(tdf)
        })

    print("\n--- COMPARATIVE RESULTS ---")
    res_df = pd.DataFrame(results)
    print(res_df.to_string())

if __name__ == "__main__":
    run_comparative_backtest()

