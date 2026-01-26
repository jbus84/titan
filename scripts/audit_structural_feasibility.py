
import polars as pl
import pandas as pd
import numpy as np
import os

def audit_structural():
    path = "data/processed/structural_labels.parquet"
    if not os.path.exists(path):
        print("Waiting for labels...")
        return
        
    df = pl.read_parquet(path)
    
    # Filter for 2025 to see current feasibility
    df = df.filter(pl.col("timestamp") >= pd.Timestamp("2025-01-01", tz="UTC"))
    
    results = []
    pairs = df["pair"].unique().to_list()
    
    for pair in pairs:
        p_df = df.filter(pl.col("pair") == pair)
        
        for N in [5, 10, 15, 25]:
            # Win Rate
            buy_lbl = p_df[f"buy_label_st{N}"]
            wins = (buy_lbl == 1).sum()
            loss = (buy_lbl == 0).sum()
            to = (buy_lbl == 2).sum()
            
            wr = wins / (wins + loss) if (wins + loss) > 0 else 0
            to_rate = to / len(p_df)
            
            # Target Size
            avg_up = p_df[f"target_up_{N}"].mean()
            avg_dn = p_df[f"target_dn_{N}"].mean()
            
            curr_price = 1.0 # Approximate for BPS calc
            if "JPY" in pair: curr_price = 150.0
            
            avg_bps = (avg_up / curr_price) * 10000 if curr_price > 0 else 0
            
            results.append({
                "Pair": pair,
                "N": N,
                "AvgBPS": avg_bps,
                "WinRate": wr,
                "Timeout": to_rate
            })
            
    res_df = pd.DataFrame(results)
    print("\n=== STRUCTURAL FEASIBILITY AUDIT (2025) ===")
    
    # Group by N to see average performance
    print("\nSummary by Horizon (N):")
    print(res_df.groupby("N")[["AvgBPS", "WinRate", "Timeout"]].mean())
    
    # Best Pairs for N=25
    print("\nTop Pairs for N=25 (Highest Potential Reward):")
    print(res_df[res_df["N"] == 25].sort_values("AvgBPS", ascending=False).head(10))

if __name__ == "__main__":
    audit_structural()
