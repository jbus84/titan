
import polars as pl
import pandas as pd
import joblib
import numpy as np
import os
import sys
from datetime import datetime, timezone

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
    from src.strategy.news_filter import NewsFilter
except ImportError:
    print("Run from root")
    sys.exit(1)

def compare_horizons():
    print("=== TITAN HORIZON COMPARATIVE AUDIT (2025 OOS) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    labels_df = pl.read_parquet("data/processed/structural_labels.parquet")
    df = df.join(labels_df, on=["pair", "timestamp"], how="left")
    
    # FILTER FOR 2025
    start_dt = datetime(2025, 1, 1, tzinfo=timezone.utc)
    audit_df = df.filter(pl.col('timestamp') >= start_dt)
    
    # News Filter
    nf = NewsFilter()
    audit_df = nf.apply_filter(audit_df)
    audit_df = audit_df.filter(pl.col('news_restricted') == False)
    
    pdf = audit_df.to_pandas()
    
    # Test all pairs
    pairs = pdf['pair'].unique()
    
    results = []
    
    for N in [5, 10, 15, 25]:
        print(f"\nEvaluating Horizon N={N}...")
        total_pnl = 0
        total_trades = 0
        wins = 0
        
        for pair in pairs:
            model_base = f"{pair.lower()}_highvel_st{N}"
            path = f"models/router/{model_base}_buy.joblib"
            
            if not os.path.exists(path):
                # Fallback to general models if specific ones don't exist
                # But for this audit, let's just use the models we trained.
                continue
                
            m_buy = joblib.load(path)
            m_sell = joblib.load(f"models/router/{model_base}_sell.joblib")
            feats = m_buy.feature_name_
            
            mask = (pdf['pair'] == pair)
            subset = pdf.loc[mask]
            if len(subset) == 0: continue
            
            X = subset[feats].fillna(0)
            p_buy = m_buy.predict_proba(X)[:, 1]
            p_sell = m_sell.predict_proba(X)[:, 1]
            
            # Simple 0.55 threshold for comparison
            th = 0.55
            
            l_up = f"buy_label_st{N}"
            l_dn = f"sell_label_st{N}"
            t_up = f"target_up_{N}"
            t_dn = f"target_dn_{N}"
            
            curr_price_mult = 1.0
            if "JPY" in pair: curr_price_mult = 1/150.0
            
            # Buy
            b_mask = p_buy > th
            if b_mask.any():
                res = subset.loc[b_mask, l_up]
                tgts = subset.loc[b_mask, t_up] * curr_price_mult * 10000
                total_pnl += (tgts * (res == 1.0)).sum() - (tgts * (res == 0.0)).sum() - (res == 2.0).sum() * 2
                total_trades += b_mask.sum()
                wins += (res == 1.0).sum()
                
            # Sell
            s_mask = p_sell > th
            if s_mask.any():
                res = subset.loc[s_mask, l_dn]
                tgts = subset.loc[s_mask, t_dn] * curr_price_mult * 10000
                total_pnl += (tgts * (res == 1.0)).sum() - (tgts * (res == 0.0)).sum() - (res == 2.0).sum() * 2
                total_trades += s_mask.sum()
                wins += (res == 1.0).sum()
        
        results.append({
            "N": N,
            "Trades": total_trades,
            "NetPnL": total_pnl,
            "WinRate": wins / total_trades if total_trades > 0 else 0,
            "PPTrade": total_pnl / total_trades if total_trades > 0 else 0
        })

    res_df = pd.DataFrame(results)
    print("\n=== STRUCTURAL HORIZON COMPARISON (Global Portfolio) ===")
    print(res_df)

if __name__ == "__main__":
    compare_horizons()
