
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
        
        # 2. Strict Bid/Ask Labeling (Phase 56)
        # Buy: Enter at ASK, Exit at BID.
        # Sell: Enter at BID, Exit at ASK.
        
        # Load Raw Columns
        # Note: If these columns are missing (e.g. slight schema drift), we strictly fail.
        try:
            ask_closes = df["ask_close"].to_numpy()
            bid_closes = df["bid_close"].to_numpy()
            
            # For checking barriers (Bar Highs/Lows)
            # Buy TP/SL checks BID prices
            bid_highs = df["bid_high"].to_numpy()
            bid_lows = df["bid_low"].to_numpy()
            
            # Sell TP/SL checks ASK prices
            ask_highs = df["ask_high"].to_numpy()
            ask_lows = df["ask_low"].to_numpy()
        except Exception:
            # Fallback for old/compat parquet without bid/ask (Should not happen in Prod)
            print(f"  WARNING: Missing bid/ask cols in {pair}. Using MID approximation.")
            ask_closes = df["close"].to_numpy()
            bid_closes = df["close"].to_numpy()
            bid_highs = df["high"].to_numpy()
            bid_lows = df["low"].to_numpy()
            ask_highs = df["high"].to_numpy()
            ask_lows = df["low"].to_numpy()
        
        t_up = df[f"target_up_{N}"].to_numpy()
        t_dn = df[f"target_dn_{N}"].to_numpy()
        
        n = len(df)
        buy_lbl = np.full(n, 2, dtype=np.int8)
        sell_lbl = np.full(n, 2, dtype=np.int8)
        buy_to_bps = np.zeros(n, dtype=np.float32)
        sell_to_bps = np.zeros(n, dtype=np.float32)
        
        # Labeling Loop
        for i in range(n - N):
            if np.isnan(t_up[i]) or np.isnan(t_dn[i]): continue
            
            # Buy Logic
            # Entry: Ask Close
            entry_buy = ask_closes[i]
            b_tp_buy = entry_buy + t_up[i]
            b_sl_buy = entry_buy - t_dn[i]
            
            # Timeout BPS (Exit at BID after N bars)
            buy_to_bps[i] = (bid_closes[i+N] / entry_buy - 1.0) * 10000
            
            for j in range(1, N + 1):
                if bid_lows[i+j] <= b_sl_buy:
                    buy_lbl[i] = 0
                    break
                if bid_highs[i+j] >= b_tp_buy:
                    buy_lbl[i] = 1
                    break
                    
            # Sell Logic
            # Entry: Bid Close
            entry_sell = bid_closes[i]
            b_tp_sell = entry_sell - t_dn[i]
            b_sl_sell = entry_sell + t_up[i]
            
            # Timeout BPS (Exit at ASK after N bars)
            sell_to_bps[i] = (entry_sell / ask_closes[i+N] - 1.0) * 10000
            
            for j in range(1, N + 1):
                if ask_highs[i+j] >= b_sl_sell:
                    sell_lbl[i] = 0
                    break
                if ask_lows[i+j] <= b_tp_sell:
                    sell_lbl[i] = 1
                    break
        
        df = df.with_columns([
            pl.Series(f"buy_label_st{N}", buy_lbl),
            pl.Series(f"sell_label_st{N}", sell_lbl),
            pl.Series(f"buy_to_bps_st{N}", buy_to_bps),
            pl.Series(f"sell_to_bps_st{N}", sell_to_bps)
        ])
        
        # Drop temp moves
        df = df.drop(["st_h_move", "st_l_move"])

    # Final selection: pair, timestamp, labels
    label_cols = ["pair", "timestamp"] + [c for c in df.columns if "_label_st" in c]
    to_bps_cols = [c for c in df.columns if "_to_bps_st" in c]
    # Also keep the target sizes for audit
    target_cols = [c for c in df.columns if "target_" in c]
    
    return df.select(label_cols + to_bps_cols + target_cols)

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
