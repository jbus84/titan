
import polars as pl
import numpy as np
import os
import sys
import glob
from multiprocessing import Pool

# Add project root
sys.path.append(os.getcwd())

def process_pair(pair_path):
    pair = os.path.basename(pair_path).split('_')[0]
    print(f"Processing {pair}...")
    
    df = pl.read_parquet(pair_path)
    
    # Columns to add
    new_cols = []
    
    for N in [5, 10, 15, 25]:
        # 1. Structural Measures
        # Use full history mean of the N-bar window range to get the "Current Structural Unit"
        # We need this to be causal, so we use a rolling window of the structural moves.
        # User said "mean moves over the last N bars".
        
        # Max high expansion relative to start of N-bar window
        st_h = (pl.col("high").rolling_max(window_size=N) - pl.col("close").shift(N)).alias("st_h_move")
        st_l = (pl.col("close").shift(N) - pl.col("low").rolling_min(window_size=N)).alias("st_l_move")
        
        df = df.with_columns([st_h, st_l])
        
        # Target is the average of these moves over the last N bars
        df = df.with_columns([
            pl.col("st_h_move").rolling_mean(window_size=N).alias(f"target_up_{N}"),
            pl.col("st_l_move").rolling_mean(window_size=N).alias(f"target_dn_{N}")
        ])
        
        # 2. Triple Barrier Labeling
        # We'll use a fast numba/vectorized method here if possible, 
        # but since we have 14 pairs and millions of rows, we'll use a chunked approach.
        
        prices = df["close"].to_numpy()
        highs = df["high"].to_numpy()
        lows = df["low"].to_numpy()
        t_up = df[f"target_up_{N}"].to_numpy()
        t_dn = df[f"target_dn_{N}"].to_numpy()
        
        n = len(prices)
        buy_lbl = np.full(n, 2, dtype=np.int8)
        sell_lbl = np.full(n, 2, dtype=np.int8)
        
        # Labeling Loop
        for i in range(n - N):
            if np.isnan(t_up[i]) or np.isnan(t_dn[i]): continue
            
            b_up = prices[i] + t_up[i]
            b_dn = prices[i] - t_dn[i]
            
            # Buy
            for j in range(1, N + 1):
                if highs[i+j] >= b_up:
                    buy_lbl[i] = 1
                    break
                if lows[i+j] <= b_dn:
                    buy_lbl[i] = 0
                    break
            
            # Sell
            for j in range(1, N + 1):
                if lows[i+j] <= b_dn:
                    sell_lbl[i] = 1
                    break
                if highs[i+j] >= b_up:
                    sell_lbl[i] = 0
                    break
        
        df = df.with_columns([
            pl.Series(f"buy_label_st{N}", buy_lbl),
            pl.Series(f"sell_label_st{N}", sell_lbl)
        ])
        
        # Drop temp moves
        df = df.drop(["st_h_move", "st_l_move"])

    # Final selection: pair, timestamp, labels
    label_cols = ["pair", "timestamp"] + [c for c in df.columns if "_label_st" in c]
    # Also keep the target sizes for audit
    target_cols = [c for c in df.columns if "target_" in c]
    
    return df.select(label_cols + target_cols)

def main():
    data_dir = "data/ml/features_ohlc_realistic"
    files = glob.glob(os.path.join(data_dir, "*_ohlc.parquet"))
    
    # Process in parallel
    with Pool() as p:
        results = p.map(process_pair, files)
        
    # Merge and Save
    final_df = pl.concat(results)
    
    output_path = "data/processed/structural_labels.parquet"
    os.makedirs("data/processed", exist_ok=True)
    final_df.write_parquet(output_path)
    print(f"Structural labels saved to {output_path}")

if __name__ == "__main__":
    main()
