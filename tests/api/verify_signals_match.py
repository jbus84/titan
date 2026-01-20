import pandas as pd
import polars as pl
import numpy as np
import glob
import sys
import os
import joblib

# Add root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.api.main import models

def run_signal_verification():
    print("=== FTMO Signals vs API Prediction Verification ===")
    
    # 1. Load Signals (Ground Truth)
    sig_path = 'src/ftmo/signals_2025.parquet'
    if not os.path.exists(sig_path):
        print("Signal file not found.")
        return
        
    df_sig = pl.read_parquet(sig_path).to_pandas()
    # Columns: timestamp, pair, side, prob, close...
    # Wait, 'prob' column is the probability of the chosen side.
    # We need prob_buy and prob_sell to verify exactly?
    # signals_2025 contains generated signals (filtered).
    # It might not contain the raw probabilities for ALL rows, only the Triggered ones.
    # And 'prob' is the probability of the *trigger*.
    
    print(f"Loaded {len(df_sig)} signals.")
    
    # 2. Load API Models
    model_dir = 'models'
    models['buy'] = joblib.load(os.path.join(model_dir, 'prod_buy.joblib'))
    models['sell'] = joblib.load(os.path.join(model_dir, 'prod_sell.joblib'))
    
    # 3. For each signal, load the features and predict
    # Optimization: processing line by line is slow. 
    # But we want to verify specific high-value signals.
    # Let's verify top 5 signals.
    
    sample = df_sig.head(5)
    
    features_dir = 'data/ml/features_ohlc'
    
    for idx, row in sample.iterrows():
        pair = row['pair']
        ts = row['timestamp']
        side = row['side']
        target_prob = row['prob']
        
        # Load feature file for this pair
        f_path = os.path.join(features_dir, f"{pair}_ohlc.parquet")
        df_feat = pl.read_parquet(f_path).filter(pl.col('timestamp') == ts).to_pandas()
        
        if len(df_feat) == 0:
            print(f"Details not found for {pair} @ {ts}")
            continue
            
        # Prepare Features
        # Match features needed by model
        expected_cols = models['buy'].feature_name_
        X = df_feat.reindex(columns=expected_cols, fill_value=0)
        
        # Predict
        p_buy = float(models['buy'].predict_proba(X)[0][1])
        p_sell = float(models['sell'].predict_proba(X)[0][1])
        
        api_prob = p_buy if side == 'BUY' else p_sell
        
        print(f"Signal {pair} {side} @ {ts}:")
        print(f"  GT Prob: {target_prob:.6f}")
        print(f"  API Prob: {api_prob:.6f}")
        
        diff = abs(target_prob - api_prob)
        if diff < 1e-5:
            print("  [PASS] Exact Match.")
        else:
            print(f"  [FAIL] Diff: {diff:.6f}")
            # If fail, could be feature drift? 
            # FTMO signals generated from `features_ohlc`.
            # We are using `features_ohlc`.
            # Should match exactly.

if __name__ == "__main__":
    run_signal_verification()
