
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

def load_models_for_year(year):
    model_dir = f"models/wfo/{year}"
    if not os.path.exists(model_dir): return None
    
    fleet_config = [
        ("EURGBP", "is_MeanReversion", 100),
        ("GBPUSD", "is_HighVelocity",  100),
        ("EURUSD", "is_HighVelocity",  100),
        ("USDJPY", "is_SlowDiffusion", 100),
        ("USDCAD", "is_HighVelocity",  100),
        ("USDCHF", "is_StickyChop",    100),
    ]
    models = {}
    for pair, reg_col, N in fleet_config:
        base = f"{pair.lower()}_{reg_col.split('_')[1].lower()}_st{N}"
        try:
            models[base] = {
                'buy': joblib.load(f"{model_dir}/{base}_buy.joblib"),
                'sell': joblib.load(f"{model_dir}/{base}_sell.joblib")
            }
        except: pass
    return models

def analyze_regimes():
    print("=== REGIME CORRELATION DIAGNOSIS (2022 vs 2025) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Add Regime Columns
    df = df.with_columns([
        ((pl.col("avg_dur_5bps") < 3.3) & (pl.col("avg_dur_3bps") < 2.5)).alias("is_HighVelocity"),
        ((pl.col("avg_dur_5bps").is_between(3.3, 4.3)) & (pl.col("avg_dur_3bps").is_between(2.0, 2.5))).alias("is_MeanReversion"),
        ((pl.col("avg_dur_5bps") > 7.0) | (pl.col("avg_dur_3bps") > 4.0)).alias("is_StickyChop"),
        ((pl.col("avg_dur_5bps").is_between(5.5, 7.0)) & (pl.col("avg_dur_3bps").is_between(3.0, 3.9))).alias("is_SlowDiffusion"),
    ])
    
    # Load Labels
    labels_df = pl.read_parquet("data/processed/structural_labels.parquet")
    df = df.join(labels_df, on=["pair", "timestamp"], how="left")
    
    nf = NewsFilter()
    df = nf.apply_filter(df)
    df = df.filter(pl.col('news_restricted') == False)
    
    years = [2022, 2025]
    
    for year in years:
        print(f"\n--- Analyzing {year} ---")
        models = load_models_for_year(year)
        if not models:
            print("No models found.")
            continue
            
        start_dt = datetime(year, 1, 1, tzinfo=timezone.utc)
        end_dt = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
        year_df = df.filter((pl.col("timestamp") >= start_dt) & (pl.col("timestamp") < end_dt))
        
        router_map = {
            "EURGBP": "eurgbp_meanreversion_st100",
            "GBPUSD": "gbpusd_highvelocity_st100",
            "EURUSD": "eurusd_highvelocity_st100",
            "USDJPY": "usdjpy_slowdiffusion_st100",
            "USDCAD": "usdcad_highvelocity_st100",
            "USDCHF": "usdchf_stickychop_st100"
        }
        
        results = []
        
        for pair, model_base in router_map.items():
            if model_base not in models: continue
            
            # Identify Regime
            if "highvelocity" in model_base: regime = "HighVelocity"
            elif "meanreversion" in model_base: regime = "MeanReversion"
            elif "slowdiffusion" in model_base: regime = "SlowDiffusion"
            elif "stickychop" in model_base: regime = "StickyChop"
            
            mask = (year_df['pair'] == pair) & (year_df[f"is_{regime}"] == True)
            pdf = year_df.filter(mask).to_pandas()
            
            if len(pdf) == 0: continue
            
            # Predict
            feature_cols = trainer.feature_cols
            missing = [c for c in feature_cols if c not in pdf.columns]
            if missing: feature_cols = [c for c in feature_cols if c in pdf.columns]
            
            X = pdf[feature_cols].fillna(0)
            
            probs_buy = models[model_base]['buy'].predict_proba(X)[:, 1]
            probs_sell = models[model_base]['sell'].predict_proba(X)[:, 1]
            
            # Calculate Base Model Accuracy (Did it match the label?)
            # Label 1 = Win, 0 = Loss.
            # Buy Accuracy
            t_buy = f"buy_pind_label_st100"
            t_sell = f"sell_pind_label_st100"
            
            buy_wins = pdf[t_buy] == 1
            sell_wins = pdf[t_sell] == 1
            
            # We care about High Confidence Signals only (Th > 0.52)
            high_conf_buy = probs_buy > 0.52
            high_conf_sell = probs_sell > 0.52
            
            # Accuracy of High Conf Buy
            acc_buy = buy_wins[high_conf_buy].mean() if high_conf_buy.sum() > 0 else np.nan
            # Accuracy of High Conf Sell
            acc_sell = sell_wins[high_conf_sell].mean() if high_conf_sell.sum() > 0 else np.nan
            
            results.append({
                'Pair': pair,
                'Regime': regime,
                'BuyCount': high_conf_buy.sum(),
                'SellCount': high_conf_sell.sum(),
                'BuyAcc': acc_buy,
                'SellAcc': acc_sell
            })
            
        print(f"{'Regime':<15} | {'Pair':<6} | {'Count':<5} | {'BaseModel Acc':<12}")
        print("-" * 45)
        for r in results:
            count = r['BuyCount'] + r['SellCount']
            # Weighted avg accuracy
            wins = (r['BuyAcc'] * r['BuyCount'] if not np.isnan(r['BuyAcc']) else 0) + \
                   (r['SellAcc'] * r['SellCount'] if not np.isnan(r['SellAcc']) else 0)
            acc = wins / count if count > 0 else 0
            
            print(f"{r['Regime']:<15} | {r['Pair']:<6} | {count:<5} | {acc:12.2%}")
            
if __name__ == "__main__":
    analyze_regimes()
