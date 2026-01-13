
import polars as pl
import pandas as pd
import numpy as np
import os
import glob
from datetime import timedelta

def run_fill_analysis():
    print("--- Starting Limit Order Fill Verification ---")
    
    # 1. Load Signals
    SIGNAL_PATH = "tests/full_backtest_results.csv"
    if not os.path.exists(SIGNAL_PATH):
        print(f"Error: {SIGNAL_PATH} not found. Run full_backtest.py first.")
        return
        
    trades_df = pd.read_csv(SIGNAL_PATH)
    trades_df["entry_ts"] = pd.to_datetime(trades_df["entry_ts"])
    
    print(f"Loaded {len(trades_df)} signals to verify.")
    
    # 2. Group by Month to load Tick Data efficiently
    trades_df["month_str"] = trades_df["entry_ts"].dt.strftime("%Y%m")
    grouped = trades_df.groupby("month_str")
    
    results = []
    
    for month, group in grouped:
        tick_file = f"data/xauusd/tick/XAUUSD_{month}_ticks.parquet"
        
        if not os.path.exists(tick_file):
            print(f"Warning: Tick file {tick_file} not found. Skipping {len(group)} trades.")
            continue
            
        print(f"\nProcessing {month} ({len(group)} trades)...")
        print(f"Loading {tick_file}...")
        
        # Load Tick Data (timestamp, bid, ask)
        # Optimization: Filter roughly to the days needed?
        # Tick files are large (~100MB). Polars handles this well.
        
        ticks = pl.read_parquet(tick_file).select(["timestamp", "bid", "ask"])
        
        # Sort just in case
        ticks = ticks.sort("timestamp")
        
        # Iterate trades in this month
        for idx, row in group.iterrows():
            ts = row["entry_ts"] # Signal Time
            side = row["type"]
            target_price = row["entry_price"] # Limit Price (Bid for Long, Ask for Short)
            
            # Define Window: Signal Time to +5 Minutes
            # We want to know if ASK touches BID (for Long)
            
            start_ts = ts
            end_ts = ts + timedelta(minutes=5)
            
            # Slice Ticks using binary search (search_sorted) for speed
            # Polars doesn't support exact timestamp slicing easily on non-index?
            # Use filter.
            
            # Optimization: Can we binary search index?
            # Actually, `ticks` is a DataFrame.
            # Let's filter.
            
            # In Polars, checking range:
            # Note: Ticks are UTC? Backtest is UTC? Yes.
            
            # For LONG (Limit Buy at Bid):
            # We need ASK <= Target Price (Seller hits our bid)
            
            # For SHORT (Limit Sell at Ask):
            # We need BID >= Target Price (Buyer lifts our offer)
            
            sub = ticks.filter(
                (pl.col("timestamp") >= start_ts) & 
                (pl.col("timestamp") <= end_ts)
            )
            
            if sub.height == 0:
                results.append({"filled": False, "fill_time": None, "slippage": 0})
                continue
            
            filled = False
            fill_time = None
            
            if side == "LONG":
                # Check if Ask drops to Limit
                # Find first row where ask <= target_price
                fill_event = sub.filter(pl.col("ask") <= target_price).head(1)
                if fill_event.height > 0:
                    filled = True
                    fill_time = (pd.to_datetime(fill_event["timestamp"][0]) - ts).total_seconds()
            
            elif side == "SHORT":
                # Check if Bid rises to Limit
                # Find first row where bid >= target_price
                fill_event = sub.filter(pl.col("bid") >= target_price).head(1)
                if fill_event.height > 0:
                    filled = True
                    fill_time = (pd.to_datetime(fill_event["timestamp"][0]) - ts).total_seconds()
            
            results.append({
                "ts": ts,
                "filled": filled,
                "fill_time_sec": fill_time
            })
            
    # 3. Analyze Results
    res_df = pd.DataFrame(results)
    
    if res_df.empty:
        print("No results generated.")
        return
        
    fill_rate = res_df["filled"].mean()
    avg_time = res_df[res_df["filled"]]["fill_time_sec"].mean()
    median_time = res_df[res_df["filled"]]["fill_time_sec"].median()
    
    print("\n--- Fill Probability Analysis ---")
    print(f"Total Signals: {len(res_df)}")
    print(f"Filled Orders: {res_df['filled'].sum()}")
    print(f"Fill Rate:     {fill_rate:.1%}")
    print(f"Avg Fill Time: {avg_time:.1f} sec")
    print(f"Med Fill Time: {median_time:.1f} sec")
    
    # Save
    res_df.to_csv("tests/fill_analysis_results.csv", index=False)
    print("Results saved to tests/fill_analysis_results.csv")

if __name__ == "__main__":
    run_fill_analysis()
