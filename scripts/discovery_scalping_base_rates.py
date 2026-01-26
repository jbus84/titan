
import polars as pl
import pandas as pd
import numpy as np
import os
import sys
from itertools import combinations
from datetime import datetime, timezone

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
    from src.strategy.news_filter import NewsFilter
except ImportError:
    print("Run from root")
    sys.exit(1)

def discovery_scalping_base_rates():
    print("=== SCALPING DISCOVERY: THE GOLDEN SETUP HUNT ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # 1. FILTER TRAIN PERIOD (2018-2023)
    # We hunt in training data.
    start_dt = datetime(2018, 1, 1, tzinfo=timezone.utc)
    end_dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
    
    df = df.filter((pl.col('timestamp') >= start_dt) & (pl.col('timestamp') < end_dt))
    
    # News Filter
    nf = NewsFilter()
    df = nf.apply_filter(df)
    df = df.filter(pl.col('news_restricted') == False)
    
    pdf = df.to_pandas()
    print(f"Search Space: {len(pdf):,} rows (2018-2023)")
    
    # 2. DEFINITIONS
    targets = [5, 10]
    pairs = ["EURUSD", "GBPUSD"]
    
    # Features to scan (Decile Binning)
    # We pick high-impact features
    scan_features = [
        'rsi_14', 'vol_1h', 'dist_sma50', 'range_1h', 'efficiency_ratio_2h',
        'rv_15m', 'atr_14', 'tick_count', 'vol_acceleration'
    ]
    
    # Create Deciles
    print("Binning Features...")
    for feat in scan_features:
        if feat in pdf.columns:
            try:
                pdf[f'{feat}_bin'] = pd.qcut(pdf[feat], 10, labels=False, duplicates='drop')
            except:
                print(f"Skipping {feat} (binning error)")
    
    bin_cols = [c for c in pdf.columns if c.endswith('_bin')]
    
    results = []
    
    # 3. SCAN LOOP
    # We look for:
    # A single feature extreme (e.g. RSI Decile 0 or 9)
    # AND Pair specific
    
    for pair in pairs:
        print(f"\nScanning {pair}...")
        pair_df = pdf[pdf['pair'] == pair]
        
        for tgt in targets:
            col_buy = f"buy_label_{tgt}"
            col_sell = f"sell_label_{tgt}"
            
            # Base Win Rate
            all_outcomes = np.concatenate([
                pair_df[col_buy].dropna().values,
                pair_df[col_sell].dropna().values
            ])
            # Filter Timeouts (Active WR)
            all_valid = all_outcomes[all_outcomes != 2.0]
            if len(all_valid) == 0: continue
            base_wr = np.mean(all_valid == 1.0)
            
            print(f"  Target {tgt}bps Base WR: {base_wr:.2%}")
            
            # Feature Scan
            for b_col in bin_cols:
                # Check each bin
                for b_val in range(10):
                    # Filter
                    subset = pair_df[pair_df[b_col] == b_val]
                    
                    # Buy Side
                    buy_outcomes = subset[col_buy].dropna()
                    buy_valid = buy_outcomes[buy_outcomes != 2.0]
                    
                    if len(buy_valid) > 200:
                        buy_wr = np.mean(buy_valid == 1.0)
                        if buy_wr > 0.55:
                            results.append({
                                'Pair': pair, 'Target': tgt, 'Setup': f"{b_col}={b_val} (BUY)",
                                'WR': buy_wr, 'Count': len(buy_valid)
                            })
                            
                    # Sell Side
                    sell_outcomes = subset[col_sell].dropna()
                    sell_valid = sell_outcomes[sell_outcomes != 2.0]
                    
                    if len(sell_valid) > 200:
                        sell_wr = np.mean(sell_valid == 1.0)
                        if sell_wr > 0.55:
                            results.append({
                                'Pair': pair, 'Target': tgt, 'Setup': f"{b_col}={b_val} (SELL)",
                                'WR': sell_wr, 'Count': len(sell_valid)
                            })
                            
    # 4. REPORT
    res_df = pd.DataFrame(results)
    
    if res_df.empty:
        print("\n[RESULT] No Golden Setups Found (>55% WR). Scalping is hard.")
    else:
        print("\n=== GOLDEN SETUPS FOUND (>55% WR) ===")
        res_df = res_df.sort_values('WR', ascending=False).head(20)
        print(res_df.to_string(index=False))
        
        # Save candidates
        res_df.to_csv("data/audit/golden_scalping_setups.csv", index=False)

if __name__ == "__main__":
    discovery_scalping_base_rates()
