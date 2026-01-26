
import polars as pl
import numpy as np
import pandas as pd
from datetime import datetime, timezone
import os
import sys

# Define structural labeling
def generate_structural_labels(df, N):
    print(f"Generating Structural Labels for N={N}...")
    
    # 1. Calculate Structural Move over N bars
    # MHM(N) = Mean of (MaxHigh in N bars - Price at start of N bars)
    df = df.with_columns([
        (pl.col("high").rolling_max(window_size=N) - pl.col("close").shift(N)).alias("st_h_move"),
        (pl.col("close").shift(N) - pl.col("low").rolling_min(window_size=N)).alias("st_l_move")
    ])
    
    # We take the rolling mean of these structural moves over a larger window (e.g. 1000 bars) 
    # to get a stable structural target, or just the last N bars if user prefers.
    # User said "mean moves ... over the last N bars". Let's try window=N first.
    df = df.with_columns([
        pl.col("st_h_move").rolling_mean(window_size=N).alias(f"mhm_{N}"),
        pl.col("st_l_move").rolling_mean(window_size=N).alias(f"mlm_{N}")
    ])
    
    # 2. Triple Barrier (Price + Barrier within N bars)
    # This is compute intensive. We'll use a simplified vectorized approach for study.
    # For a TRUE label, we need to check the future.
    
    prices = df["close"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    mhm = df[f"mhm_{N}"].to_numpy()
    mlm = df[f"mlm_{N}"].to_numpy()
    
    n_rows = len(prices)
    buy_labels = np.full(n_rows, 2, dtype=np.int8) # Default Timeout
    sell_labels = np.full(n_rows, 2, dtype=np.int8)
    
    # Average target size in BPS
    avg_target_bps = np.nanmean(mhm / prices) * 10000
    print(f"  Average Target Size ({N} bars): {avg_target_bps:.2f} BPS")

    # Vectorized loop (chunked)
    for i in range(n_rows - N):
        if np.isnan(mhm[i]) or np.isnan(mlm[i]): continue
        
        target_up = prices[i] + mhm[i]
        target_dn = prices[i] - mlm[i]
        
        # Check future N bars
        res_buy = 2
        res_sell = 2
        
        for j in range(1, N + 1):
            curr_h = highs[i+j]
            curr_l = lows[i+j]
            
            # Buy Label
            if curr_h >= target_up:
                res_buy = 1
                break
            if curr_l <= target_dn:
                res_buy = 0
                break
                
        for j in range(1, N + 1):
            curr_h = highs[i+j]
            curr_l = lows[i+j]
            
            # Sell Label
            if curr_l <= target_dn:
                res_sell = 1
                break
            if curr_h >= target_up:
                res_sell = 0
                break
        
        buy_labels[i] = res_buy
        sell_labels[i] = res_sell
        
    return buy_labels, sell_labels, avg_target_bps

def study():
    pair = "EURUSD"
    path = f"data/ml/features_ohlc_realistic/{pair}_ohlc.parquet"
    if not os.path.exists(path):
        print(f"Missing {path}")
        return
        
    df = pl.read_parquet(path)
    
    results = []
    for N in [5, 10, 15, 25]:
        buy, sell, avg_bps = generate_structural_labels(df, N)
        
        # Stats
        b_wins = (buy == 1).sum()
        b_loss = (buy == 0).sum()
        b_to = (buy == 2).sum()
        
        results.append({
            "N": N,
            "AvgBPS": avg_bps,
            "WinRate": b_wins / (b_wins + b_loss) if (b_wins + b_loss) > 0 else 0,
            "TimeoutRate": b_to / len(buy)
        })
        
    print("\n=== STRUCTURAL TARGET STUDY ===")
    res_df = pd.DataFrame(results)
    print(res_df)

if __name__ == "__main__":
    study()
