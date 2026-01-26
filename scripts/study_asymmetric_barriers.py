
import glob
import os
import sys
import polars as pl
import numpy as np
import pandas as pd

# Add project root to sys.path
sys.path.append(os.getcwd())

def study_barriers():
    print("=== ASYMMETRIC BARRIER STUDY (RR 2.5) ===")
    
    data_dir = "data/ml/features_ohlc_realistic"
    files = glob.glob(os.path.join(data_dir, '*.parquet'))
    
    if not files:
        print("No data.")
        return

    # Use a subset of pairs for speed
    subset_pairs = ["USDJPY", "EURUSD", "GBPUSD"]
    files = [f for f in files if any(p in f for p in subset_pairs)]
    
    print(f"Loading {len(files)} files for study...")
    all_dfs = [pl.read_parquet(f) for f in files]
    df = pl.concat(all_dfs, how='diagonal').sort('timestamp')

    # Use a large time-contiguous block (e.g. 100,000 bars)
    block_size = 100000
    if len(df) > block_size:
        sample_df = df.tail(block_size)
    else:
        sample_df = df
    sample_df = sample_df.sort('timestamp')
    
    # Study Settings
    rr = 2.5
    sl_candidates = [5.0, 7.5, 10.0, 15.0, 20.0]
    horizons_h = [2, 4, 6, 8] # Hours
    
    results = []
    
    ask_high = sample_df['ask_high'].to_numpy()
    ask_low = sample_df['ask_low'].to_numpy()
    bid_high = sample_df['bid_high'].to_numpy()
    bid_low = sample_df['bid_low'].to_numpy()
    ask_close = sample_df['ask_close'].to_numpy()
    bid_close = sample_df['bid_close'].to_numpy()
    n = len(sample_df)

    for sl in sl_candidates:
        tp = sl * rr
        for h_hours in horizons_h:
            h = h_hours * 4 # 15m bars
            print(f"Testing SL={sl}, TP={tp}, Horizon={h_hours}h...")
            
            tp_hits = 0
            sl_hits = 0
            tos = 0
            
            for i in range(0, n - h, 20): # Step 20 for speed
                entry = ask_close[i]
                tp_limit = entry * (1 + tp/10000)
                sl_limit = entry * (1 - sl/10000)
                
                hits_tp = np.where(bid_high[i+1:i+h+1] >= tp_limit)[0]
                hits_sl = np.where(bid_low[i+1:i+h+1] <= sl_limit)[0]
                
                if len(hits_tp) > 0 and (len(hits_sl) == 0 or hits_tp[0] < hits_sl[0]):
                    tp_hits += 1
                elif len(hits_sl) > 0:
                    sl_hits += 1
                else:
                    tos += 1
            
            total = tp_hits + sl_hits + tos
            results.append({
                'SL': sl, 'TP': tp, 'Horizon_H': h_hours,
                'TP_Rate': tp_hits / total,
                'SL_Rate': sl_hits / total,
                'TO_Rate': tos / total,
                'Expectancy': (tp * (tp_hits/total)) - (sl * (sl_hits/total))
            })
            
    res_df = pd.DataFrame(results)
    print("\n--- Barrier Study Results (Contiguous Block) ---")
    print(res_df.sort_values('Expectancy', ascending=False))
    
    best = res_df[res_df['TO_Rate'] < 0.40].sort_values('Expectancy', ascending=False)
    if not best.empty:
        print("\n--- Best Options (TO < 40%) ---")
        print(best.head(5))

if __name__ == "__main__":
    study_barriers()
