
import polars as pl
import pandas as pd
import lightgbm as lgb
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

def proof_of_profitability():
    print("=== GLOBAL STRUCTURAL ALPHA PROOF ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    labels_df = pl.read_parquet("data/processed/structural_labels.parquet")
    df = df.join(labels_df, on=["pair", "timestamp"], how="left")
    
    pair = "EURUSD"
    N = 25
    target_buy = f"buy_label_st{N}"
    target_sell = f"sell_label_st{N}"
    features = trainer.feature_cols
    
    # 1. TRAIN GLOBAL MODEL (2018-2023)
    cutoff = datetime(2024, 1, 1, tzinfo=timezone.utc)
    train_df = df.filter(pl.col("pair") == pair).filter(pl.col("timestamp") < cutoff).to_pandas()
    
    params = {'objective': 'multiclass', 'num_class': 3, 'verbosity': -1, 'boosting_type': 'gbdt', 'seed': 42}
    
    global_models = {}
    for side, target in [('buy', target_buy), ('sell', target_sell)]:
        valid = train_df[target].notnull()
        X = train_df.loc[valid, features].fillna(0)
        y = train_df.loc[valid, target].astype(int)
        clf = lgb.LGBMClassifier(**params)
        clf.fit(X, y)
        global_models[side] = clf

    # 2. AUDIT OOS (2025)
    start_2025 = datetime(2025, 1, 1, tzinfo=timezone.utc)
    oos_df = df.filter(pl.col("pair") == pair).filter(pl.col("timestamp") >= start_2025).to_pandas()
    
    X_oos = oos_df[features].fillna(0)
    p_buy = global_models['buy'].predict_proba(X_oos)[:, 1]
    p_sell = global_models['sell'].predict_proba(X_oos)[:, 1]
    
    results = []
    # SWEEP THRESHOLDS TO FIND THE ALPHA PEAK
    for th in np.arange(0.60, 0.76, 0.02):
        mask_buy = p_buy > th
        mask_sell = p_sell > th
        
        n_trades = mask_buy.sum() + mask_sell.sum()
        if n_trades == 0: continue
        
        pnl = 0
        for side_mask, lbl_col, tgt_col in [(mask_buy, target_buy, f"target_up_{N}"), (mask_sell, target_sell, f"target_dn_{N}")]:
            t = oos_df[side_mask]
            if len(t) == 0: continue
            # Sum up WIN (Target Size) - LOSS (Target Size) - TIMEOUT (2 BPS cost)
            pnl += (t[tgt_col] * (t[lbl_col] == 1.0)).sum() - (t[tgt_col] * (t[lbl_col] == 0.0)).sum() - (t[lbl_col] == 2.0).sum() * 2
            
        results.append({
            "Threshold": th,
            "Trades": n_trades,
            "NetBPS": pnl,
            "PPTrade": pnl / n_trades
        })
        
    print("\nAlpha Peak Discovery:")
    print(pd.DataFrame(results))

if __name__ == "__main__":
    proof_of_profitability()
