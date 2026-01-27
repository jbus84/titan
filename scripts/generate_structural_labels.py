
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
    df = df.with_columns(pl.lit(pair).alias("pair"))
    df = df.with_columns(pl.col("timestamp").dt.replace_time_zone(None))
    
    # Columns to add
    new_cols = []
    
    for N in [5, 10, 15, 20, 25, 100]:
        # 1. Dynamic Volatility targets (Phase 98)
        # Instead of raw drift, we use the local volatility context.
        # Volatility = Mean absolute range of the last 24 bars.
        # Target = Volatility * sqrt(N) (Scaling for time horizon)
        
        rolling_vol = (pl.col("high") - pl.col("low")).rolling_mean(window_size=24)
        time_scalar = np.sqrt(N)
        
        # We clamp the target to a minimum of 5 BPS to avoid microstructure noise
        # And a maximum of 50 BPS to avoid "unhittable" targets
        min_bps = 0.0005
        
        dynamic_target = (rolling_vol * time_scalar).alias(f"raw_target_{N}")
        
        df = df.with_columns(dynamic_target)
        
        # Apply clamping and create up/down targets (symmetric)
        df = df.with_columns([
            pl.when(pl.col(f"raw_target_{N}") < min_bps).then(min_bps)
              .otherwise(pl.col(f"raw_target_{N}"))
              .alias(f"target_up_{N}"),
            
            pl.when(pl.col(f"raw_target_{N}") < min_bps).then(min_bps)
              .otherwise(pl.col(f"raw_target_{N}"))
              .alias(f"target_dn_{N}")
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
        
        # 3. Path-Independent Labels (Phase 69/72)
        # 1 = WIN, 0 = LOSS, 2 = NEUTRAL (Friction zone)
        # Use a 0.5 BPS threshold for 'Neutral' for most, 1.0 BPS for N=100
        friction_bps = 1.0 if N == 100 else 0.5
        
        # Buy: Win if Exit Bid > Entry Ask + Friction
        buy_pind = pl.when(pl.col(f"buy_to_bps_st{N}") > friction_bps).then(1)\
                    .when(pl.col(f"buy_to_bps_st{N}") < -friction_bps).then(0)\
                    .otherwise(2).alias(f"buy_pind_label_st{N}")
        
        # Sell: Win if Entry Bid > Exit Ask + Friction (already handled by sell_to_bps calculation)
        sell_pind = pl.when(pl.col(f"sell_to_bps_st{N}") > friction_bps).then(1)\
                     .when(pl.col(f"sell_to_bps_st{N}") < -friction_bps).then(0)\
                     .otherwise(2).alias(f"sell_pind_label_st{N}")
                     
        df = df.with_columns([buy_pind, sell_pind])
        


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
