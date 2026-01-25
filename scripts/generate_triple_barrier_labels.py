
import glob
import os
import sys
import polars as pl
import numpy as np
from datetime import datetime, timezone

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.core import titan_config as cfg

def generate_labels():
    print("=== TRIPLE BARRIER LABEL GENERATOR ===")
    
    data_dir = "data/ml/features_ohlc_realistic"
    feature_files = glob.glob(os.path.join(data_dir, '*.parquet'))
    
    if not feature_files:
        print(f"Error: No OHLC files found at {data_dir}")
        return

    print(f"Loading {len(feature_files)} OHLC files...")
    all_dfs = []
    for f in feature_files:
        pair_name = os.path.basename(f).replace('_ohlc.parquet', '')
        df_p = pl.read_parquet(f)
        df_p = df_p.with_columns(pl.lit(pair_name).alias('pair'))
        all_dfs.append(df_p)
        
    df = pl.concat(all_dfs, how='diagonal')
    
    # Sort for safety
    df = df.sort(['pair', 'timestamp'])
    
    # Labels to compute
    # Format: (TP, SL, Horizon)
    scenarios = [
        (3.0, 3.0, 16),
        (5.0, 1.0, 16), # Testing tight stops?
        (5.0, 5.0, 16),
        (10.0, 10.0, 16),
        (20.0, 20.0, 24),
        (25.0, 10.0, 32), # THE 2.5 RR TARGET
        (25.0, 25.0, 32),
        (50.0, 50.0, 64)
    ]
    
    def compute_pair_labels(pair_df):
        ask_high = pair_df['ask_high'].to_numpy()
        ask_low = pair_df['ask_low'].to_numpy()
        bid_high = pair_df['bid_high'].to_numpy()
        bid_low = pair_df['bid_low'].to_numpy()
        ask_close = pair_df['ask_close'].to_numpy()
        bid_close = pair_df['bid_close'].to_numpy()
        
        n = len(pair_df)
        results = {}
        
        for tp_bps, sl_bps, h in scenarios:
            name_tp = int(tp_bps)
            name_sl = int(sl_bps)
            col_suffix = f"{name_tp}_{name_sl}" if name_tp != name_sl else f"{name_tp}"
            
            buy_labels = np.full(n, 2.0)
            sell_labels = np.full(n, 2.0)
            
            for i in range(n - h):
                entry_buy = ask_close[i]
                entry_sell = bid_close[i]
                
                buy_hits_tp = -1
                buy_hits_sl = -1
                sell_hits_tp = -1
                sell_hits_sl = -1
                
                tp_val = entry_buy * (1 + tp_bps/10000)
                sl_val = entry_buy * (1 - sl_bps/10000)
                
                tp_sell_val = entry_sell * (1 - tp_bps/10000)
                sl_sell_val = entry_sell * (1 + sl_bps/10000)
                
                for s in range(1, h + 1):
                    # BUY Path
                    if buy_hits_tp == -1 and buy_hits_sl == -1:
                        if bid_high[i+s] >= tp_val: buy_hits_tp = s
                        elif bid_low[i+s] <= sl_val: buy_hits_sl = s
                        
                    # SELL Path
                    if sell_hits_tp == -1 and sell_hits_sl == -1:
                        if ask_low[i+s] <= tp_sell_val: sell_hits_tp = s
                        elif ask_high[i+s] >= sl_sell_val: sell_hits_sl = s
                
                # Assign
                if buy_hits_tp != -1 and (buy_hits_sl == -1 or buy_hits_tp < buy_hits_sl): buy_labels[i] = 1.0
                elif buy_hits_sl != -1: buy_labels[i] = 0.0
                
                if sell_hits_tp != -1 and (sell_hits_sl == -1 or sell_hits_tp < sell_hits_sl): sell_labels[i] = 1.0
                elif sell_hits_sl != -1: sell_labels[i] = 0.0
                
            results[f"buy_label_{col_suffix}"] = buy_labels
            results[f"sell_label_{col_suffix}"] = sell_labels
            
        return pair_df.with_columns([pl.Series(k, v) for k, v in results.items()])

    print("Computing Multi-Target Triple Barrier Labels (Including Asymmetric)...")
    # Process each pair
    pairs = df['pair'].unique().to_list()
    final_dfs = []
    
    for p in pairs:
        print(f"  Processing {p}...")
        p_df = df.filter(pl.col('pair') == p)
        final_dfs.append(compute_pair_labels(p_df))
        
    master_labels = pl.concat(final_dfs)
    
    # Keep only ID cols and labels to save space
    label_cols = []
    for tp, sl, h in scenarios:
        sfx = f"{int(tp)}_{int(sl)}" if int(tp) != int(sl) else f"{int(tp)}"
        label_cols.extend([f"buy_label_{sfx}", f"sell_label_{sfx}"])
        
    out_df = master_labels.select(['pair', 'timestamp'] + label_cols)
    
    output_path = "data/processed/triple_barrier_labels.parquet"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    out_df.write_parquet(output_path)
    
    print(f"\nSuccess! Cached labels saved to: {output_path}")
    print(f"Schema: {out_df.columns}")

if __name__ == "__main__":
    generate_labels()
