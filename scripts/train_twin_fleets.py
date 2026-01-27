
import polars as pl
import pandas as pd
import joblib
import numpy as np
import os
import sys
from lightgbm import LGBMClassifier

# Add project root
sys.path.append(os.getcwd())
from datetime import datetime, timezone
from src.forge.train import TitanTrainer

def train_twins(year=2025):
    print(f"=== Training Twin Fleets (Phase 86) for OOS {year} ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Join Labels
    labels_df = pl.read_parquet("data/processed/structural_labels.parquet")
    df = df.join(labels_df, on=["pair", "timestamp"], how="left")
    
    # Filter for training data ONLY (Prior to OOS Year)
    train_cutoff = datetime(year, 1, 1, tzinfo=timezone.utc)
    df = df.filter(pl.col("timestamp") < train_cutoff)
    print(f"  Training for OOS year {year}, using {len(df)} rows < {train_cutoff}")
    
    # Add Regime Columns (Derived from duration features)
    df = df.with_columns([
        ((pl.col("avg_dur_5bps") < 3.3) & (pl.col("avg_dur_3bps") < 2.5)).alias("is_HighVelocity"),
        ((pl.col("avg_dur_5bps").is_between(3.3, 4.3)) & (pl.col("avg_dur_3bps").is_between(2.0, 2.5))).alias("is_MeanReversion"),
        ((pl.col("avg_dur_5bps") > 7.0) | (pl.col("avg_dur_3bps") > 4.0)).alias("is_StickyChop"),
        ((pl.col("avg_dur_5bps").is_between(5.5, 7.0)) & (pl.col("avg_dur_3bps").is_between(3.0, 3.9))).alias("is_SlowDiffusion"),
    ])
    
    # Define Regimes (Switcher Logic)
    # Threshold 35 based on clustering analysis (Trend Mean 39.8, Chop Mean 33.0)
    df_trend = df.filter(pl.col("adx_1d") > 35)
    df_chop = df.filter(pl.col("adx_1d") <= 35)
    
    print(f"  Trend Rows: {len(df_trend)}")
    print(f"  Chop Rows: {len(df_chop)}")
    
    fleet_config = [
        ("EURGBP", "is_MeanReversion", 100),
        ("GBPUSD", "is_HighVelocity",  100),
        ("EURUSD", "is_HighVelocity",  100),
        ("USDJPY", "is_SlowDiffusion", 100),
        ("USDCAD", "is_HighVelocity",  100),
        ("USDCHF", "is_StickyChop",    100),
    ]
    
    output_base = f"models/twins/{year}"
    os.makedirs(f"{output_base}/trend", exist_ok=True)
    os.makedirs(f"{output_base}/reversion", exist_ok=True)
    
    for pair, reg_col, N in fleet_config:
        print(f"  Training {pair} Twins...")
        
        # 1. Reversion Twin (Chop Regime)
        mask_chop = (df_chop["pair"] == pair) & (df_chop[reg_col] == True)
        pdf_chop = df_chop.filter(mask_chop).to_pandas()
        
        if len(pdf_chop) > 1000:
            X = pdf_chop[trainer.feature_cols].fillna(0)
            y_buy = pdf_chop[f"buy_label_st{N}"]
            y_sell = pdf_chop[f"sell_label_st{N}"]
            
            clf_buy = LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
            clf_buy.fit(X, y_buy)
            joblib.dump(clf_buy, f"{output_base}/reversion/{pair.lower()}_st{N}_buy.joblib")
            
            clf_sell = LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
            clf_sell.fit(X, y_sell)
            joblib.dump(clf_sell, f"{output_base}/reversion/{pair.lower()}_st{N}_sell.joblib")
            print(f"    Reversion Twin Saved.")
        else:
            print(f"    Skipping Reversion Twin (Not enough data).")
            
        # 2. Trend Twin (Trend Regime)
        mask_trend = (df_trend["pair"] == pair) & (df_trend[reg_col] == True)
        pdf_trend = df_trend.filter(mask_trend).to_pandas()
        
        if len(pdf_trend) > 1000:
            X = pdf_trend[trainer.feature_cols].fillna(0)
            y_buy = pdf_trend[f"buy_label_st{N}"]
            y_sell = pdf_trend[f"sell_label_st{N}"]
            
            clf_buy = LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
            clf_buy.fit(X, y_buy)
            joblib.dump(clf_buy, f"{output_base}/trend/{pair.lower()}_st{N}_buy.joblib")
            
            clf_sell = LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
            clf_sell.fit(X, y_sell)
            joblib.dump(clf_sell, f"{output_base}/trend/{pair.lower()}_st{N}_sell.joblib")
            print(f"    Trend Twin Saved.")
        else:
            print(f"    Skipping Trend Twin (Not enough data).")

if __name__ == "__main__":
    # For initial test, train on everything PRIOR to 2022 to simulate the first WFO window?
    # No, let's just train on the full history to see if it's possible to win in OOS.
    train_twins(year=2022)
