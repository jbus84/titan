
import polars as pl
import pandas as pd
import lightgbm as lgb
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

def audit_regime_redundancy():
    print("=== REGIME REDUNDANCY AUDIT (GLOBAL vs SPECIALIST) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Define Regime Labels (Current Standard)
    df = df.with_columns([
        ((pl.col("avg_dur_5bps") < 3.3) & (pl.col("avg_dur_3bps") < 2.5)).alias("is_HighVelocity"),
        ((pl.col("avg_dur_5bps").is_between(3.3, 4.3)) & (pl.col("avg_dur_3bps").is_between(2.0, 2.5))).alias("is_MeanReversion"),
        ((pl.col("avg_dur_5bps") > 7.0) | (pl.col("avg_dur_3bps") > 4.0)).alias("is_StickyChop"),
        ((pl.col("avg_dur_5bps").is_between(5.5, 7.0)) & (pl.col("avg_dur_3bps").is_between(3.0, 3.9))).alias("is_SlowDiffusion"),
    ])
    
    labels_df = pl.read_parquet("data/processed/structural_labels.parquet")
    df = df.join(labels_df, on=["pair", "timestamp"], how="left")
    
    pair = "EURUSD"
    N = 25
    target_buy = f"buy_label_st{N}"
    target_sell = f"sell_label_st{N}"
    features = trainer.feature_cols
    
    # 1. TRAIN GLOBAL MODEL (2018-2023, No Regime Filter)
    cutoff = datetime(2024, 1, 1, tzinfo=timezone.utc)
    train_df = df.filter(pl.col("pair") == pair).filter(pl.col("timestamp") < cutoff).to_pandas()
    
    print(f"Training Global Model on {len(train_df):,} rows...")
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
    oos_df = df.filter(pl.col("pair") == pair).filter(pl.col("timestamp") >= start_2025)
    
    # News Filter
    nf = NewsFilter()
    oos_df = nf.apply_filter(oos_df)
    oos_df = oos_df.filter(pl.col('news_restricted') == False).to_pandas()
    
    X_oos = oos_df[features].fillna(0)
    oos_df['prob_buy_global'] = global_models['buy'].predict_proba(X_oos)[:, 1]
    oos_df['prob_sell_global'] = global_models['sell'].predict_proba(X_oos)[:, 1]
    
    # Load Specialist for Comparison
    spec_buy = joblib.load(f"models/router/eurusd_highvel_st25_buy.joblib")
    spec_sell = joblib.load(f"models/router/eurusd_highvel_st25_sell.joblib")
    
    oos_df['prob_buy_spec'] = spec_buy.predict_proba(X_oos)[:, 1]
    oos_df['prob_sell_spec'] = spec_sell.predict_proba(X_oos)[:, 1]
    
    # 3. COMPARE
    # Metric: Performance @ Th=0.60
    th = 0.60
    
    results = []
    # Test 1: Full OOS (Global can trade anywhere, Specialist only HighVel)
    # Test 2: Intra-Regime (Both restricted to HighVel)
    
    for mode in ["Global", "Specialist", "Global_IntraRegime"]:
        p_buy = f"prob_buy_{'global' if 'Global' in mode else 'spec'}"
        p_sell = f"prob_sell_{'global' if 'Global' in mode else 'spec'}"
        
        if mode == "Specialist" or mode == "Global_IntraRegime":
            mask_buy = (oos_df[p_buy] > th) & (oos_df['is_HighVelocity'] == True)
            mask_sell = (oos_df[p_sell] > th) & (oos_df['is_HighVelocity'] == True)
        else: # Global Full
            mask_buy = oos_df[p_buy] > th
            mask_sell = oos_df[p_sell] > th
            
        trades_buy = oos_df[mask_buy]
        trades_sell = oos_df[mask_sell]
        
        pnl = 0
        total_trades = len(trades_buy) + len(trades_sell)
        
        for t in [trades_buy, trades_sell]:
            if len(t) == 0: continue
            side = 'buy' if t.equals(trades_buy) else 'sell'
            lbl_col = target_buy if side == 'buy' else target_sell
            tgt_col = f"target_{'up' if side == 'buy' else 'dn'}_{N}"
            
            pnl += (t[tgt_col] * (t[lbl_col] == 1.0)).sum() - (t[tgt_col] * (t[lbl_col] == 0.0)).sum() - (t[lbl_col] == 2.0).sum() * 2
            
        results.append({
            "Mode": mode,
            "Trades": total_trades,
            "NetBPS": pnl,
            "PPTrade": pnl / total_trades if total_trades > 0 else 0
        })

    print("\n=== COMPARISON RESULTS (2025 OOS) ===")
    print(pd.DataFrame(results))

if __name__ == "__main__":
    audit_regime_redundancy()
