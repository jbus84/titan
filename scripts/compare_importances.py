
import polars as pl
import pandas as pd
import joblib
import numpy as np
import os
import sys

def compare_feature_importances():
    print("=== TITAN FEATURE IMPORTANCE COMPARISON (st5 vs st25) ===")
    
    model_dir = "models/router"
    horizons = [5, 10, 15, 25]
    pair = "eurusd" # Use EURUSD as the benchmark
    
    importance_data = []
    
    for N in horizons:
        model_name = f"{pair}_highvel_st{N}_buy"
        path = os.path.join(model_dir, f"{model_name}.joblib")
        
        if not os.path.exists(path):
            print(f"Model {model_name} not found.")
            continue
            
        model = joblib.load(path)
        feats = model.feature_name_
        imps = model.feature_importances_
        
        # Normalize importances
        norm_imps = (imps / imps.sum()) * 100
        
        for f, imp in zip(feats, norm_imps):
            importance_data.append({
                "N": N,
                "Feature": f,
                "Importance": imp
            })
            
    df = pd.DataFrame(importance_data)
    
    # Pivot for comparison
    pivot_df = df.pivot(index='Feature', columns='N', values='Importance').fillna(0)
    
    # Add a "Delta" column (Difference between 25 and 5)
    pivot_df['Delta (25-5)'] = pivot_df[25] - pivot_df[5]
    
    print("\nTop Features by Horizon:")
    for N in horizons:
        print(f"\n--- N={N} (Top 10) ---")
        print(pivot_df[N].sort_values(ascending=False).head(10))
        
    print("\nFeatures that GAIN importance as horizon length increases (N=5 -> N=25):")
    print(pivot_df.sort_values('Delta (25-5)', ascending=False)['Delta (25-5)'].head(10))

    print("\nFeatures that LOSE importance as horizon length increases (N=5 -> N=25):")
    print(pivot_df.sort_values('Delta (25-5)', ascending=True)['Delta (25-5)'].head(10))

if __name__ == "__main__":
    compare_feature_importances()
