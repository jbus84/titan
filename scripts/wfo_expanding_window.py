
import polars as pl
import pandas as pd
import joblib
import numpy as np
import os
import sys
import shutil
from datetime import datetime, timezone
from joblib import Parallel, delayed

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
    from src.strategy.news_filter import NewsFilter
    from src.strategy.ftmo_sim import precompute_trade_outcomes
except ImportError:
    print("Run from root")
    sys.exit(1)

def train_for_window(train_df, year):
    """Train the N=100 fleet on the given training dataframe."""
    print(f"  Training Fleet on data < {year} ({len(train_df)} rows)...")
    
    # Same config as scripts/train_regime_router.py
    fleet_config = [
        ("EURGBP", "is_MeanReversion", 100),
        ("GBPUSD", "is_HighVelocity",  100),
        ("EURUSD", "is_HighVelocity",  100),
        ("USDJPY", "is_SlowDiffusion", 100),
        ("USDCAD", "is_HighVelocity",  100),
        ("USDCHF", "is_StickyChop",    100),
    ]
    
    output_dir = f"models/wfo/{year}"
    os.makedirs(output_dir, exist_ok=True)
    
    trainer = TitanTrainer() 
    # trainer.load_data() is not needed as we pass df, but we need an instance to call train implementation if exposed,
    # or we can manually train using LightGBM as in train_regime_router.py
    # For speed/simplicity, I will copy the minimal training logic here or instantiate TitanTrainer for feature prep?
    # TitanTrainer.train_model is standard.
    
    # We'll use the trainer.train_model method but we need to adhere to the params used in production.
    # Production params in train_regime_router.py:
    # params = {'learning_rate': 0.05, 'num_leaves': 31, 'n_estimators': 500}
    # and explicit weighting.
    
    models = {}
    
    for pair, reg_col, N in fleet_config:
        model_name_buy = f"{pair.lower()}_{reg_col.split('_')[1].lower()}_st{N}_buy"
        model_name_sell = f"{pair.lower()}_{reg_col.split('_')[1].lower()}_st{N}_sell"
        
        # Filter Train Data
        mask = (train_df["pair"] == pair) & (train_df[reg_col] == True)
        pdf = train_df.filter(mask).to_pandas()
        
        if len(pdf) < 1000:
            print(f"    Skipping {pair} {reg_col}: Not enough data ({len(pdf)})")
            continue
            
        # Features (Use Trainer's definition to match production)
        feature_cols = trainer.feature_cols
        
        # Check matching columns
        missing = [c for c in feature_cols if c not in pdf.columns]
        if missing:
            # Fallback: strict intersection to avoid crash, but warn
            print(f"    WARNING: Missing cols: {missing[:5]}...")
            feature_cols = [c for c in feature_cols if c in pdf.columns]
        
        X = pdf[feature_cols].fillna(0)
        
        # Targets (Path Independent 3-class)
        t_buy = f"buy_pind_label_st{N}"
        t_sell = f"sell_pind_label_st{N}"
        y_buy = pdf[t_buy]
        y_sell = pdf[t_sell]
        
        # Train Buy
        # Use simple LGBMClassifier directly to ensure exact replication of logic
        from lightgbm import LGBMClassifier
        clf_buy = LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
        clf_buy.fit(X, y_buy)
        joblib.dump(clf_buy, f"{output_dir}/{model_name_buy}.joblib")
        
        # Train Sell
        clf_sell = LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
        clf_sell.fit(X, y_sell)
        joblib.dump(clf_sell, f"{output_dir}/{model_name_sell}.joblib")
        
        models[model_name_buy.replace("_buy", "")] = {'buy': clf_buy, 'sell': clf_sell}
        
    return models

def audit_year(target_year, df, models, th=0.52):
    """Audit the models on the specific year."""
    print(f"  Auditing {target_year}...")
    
    # Filter for target year
    start_dt = datetime(target_year, 1, 1, tzinfo=timezone.utc)
    end_dt = datetime(target_year + 1, 1, 1, tzinfo=timezone.utc)
    
    # Handle 2025/current year appropriately (end_dt might be future)
    # The filter < end_dt handles it.
    
    audit_df = df.filter((pl.col("timestamp") >= start_dt) & (pl.col("timestamp") < end_dt))
    
    # News Filter
    nf = NewsFilter()
    audit_df = nf.apply_filter(audit_df)
    audit_df = audit_df.filter(pl.col('news_restricted') == False)
    
    # Router Map (Same as script)
    router_map = {
        "EURGBP": "eurgbp_meanreversion_st100",
        "GBPUSD": "gbpusd_highvelocity_st100",
        "EURUSD": "eurusd_highvelocity_st100",
        "USDJPY": "usdjpy_slowdiffusion_st100",
        "USDCAD": "usdcad_highvelocity_st100",
        "USDCHF": "usdchf_stickychop_st100"
    }
    
    N = 100
    candidates = []
    target_up_col = f"target_up_{N}"
    target_dn_col = f"target_dn_{N}"
    
    for pair, model_base in router_map.items():
        if model_base not in models: continue
        
        # Regime Logic
        if "highvelocity" in model_base: reg_col = "is_HighVelocity"
        elif "meanreversion" in model_base: reg_col = "is_MeanReversion"
        elif "slowdiffusion" in model_base: reg_col = "is_SlowDiffusion"
        elif "stickychop" in model_base: reg_col = "is_StickyChop"
        else: reg_col = "is_HighVelocity"
        
        mask = (audit_df['pair'] == pair) & (audit_df[reg_col] == True)
        pdf = audit_df.filter(mask).to_pandas()
        
        if len(pdf) == 0: continue
        
        # Predict
        feature_cols = models[model_base]['buy'].feature_name_
        X = pdf[feature_cols].fillna(0)
        
        probs_buy = models[model_base]['buy'].predict_proba(X)
        probs_sell = models[model_base]['sell'].predict_proba(X)
        
        for row, p_buy, p_sell in zip(pdf.itertuples(), probs_buy, probs_sell):
            p_win_b = p_buy[1]
            p_win_s = p_sell[1]
            p_loss_b = p_buy[0]
            p_loss_s = p_sell[0]
            
            t_up = getattr(row, target_up_col)
            t_dn = getattr(row, target_dn_col)
            skew = max(t_up, t_dn) / min(t_up, t_dn + 1e-9)
            if skew > 1.5: continue
            
            barrier_inf = 1000.0
            
            # INVERSE CONSENSUS LOGIC (Th=0.52 from Phase 79)
            # Original Buy -> SELL
            if (p_win_b > th) and (p_loss_s > th):
                candidates.append({
                    'pair': pair, 'time': row.timestamp, 'price': row.close,
                    'type': 'SELL', 
                    'tp': barrier_inf, 'sl': barrier_inf, 
                    'timeout_hours': N/4.0, 'yyyymm': row.timestamp.strftime('%Y%m')
                })
            # Original Sell -> BUY
            elif (p_win_s > th) and (p_loss_b > th):
                candidates.append({
                    'pair': pair, 'time': row.timestamp, 'price': row.close,
                    'type': 'BUY', 
                    'tp': barrier_inf, 'sl': barrier_inf, 
                    'timeout_hours': N/4.0, 'yyyymm': row.timestamp.strftime('%Y%m')
                })
                
    if not candidates:
        print(f"  {target_year}: No signals found.")
        return 0, 0, 0
        
    trades = precompute_trade_outcomes(candidates)
    if not trades:
        print(f"  {target_year}: No executed trades.")
        return 0, 0, 0
        
    # Net PnL (Gross - 0.5 bps cost)
    net_bps = [t['gross_pnl_bps'] - 0.5 for t in trades]
    total_alpha = sum(net_bps)
    win_rate = (np.array(net_bps) > 0).mean()
    
    return len(trades), win_rate, total_alpha

def run_wfo():
    print("=== TITAN WALK-FORWARD OPTIMIZATION (2022-2025) ===")
    print("Strategy: N=100 Inverse Consensus (Th=0.52)")
    print("Training: Expanding Window (2018-Year-1)")
    
    # 1. Load Data
    print("Loading Dataset...")
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Add Regime Columns
    df = df.with_columns([
        ((pl.col("avg_dur_5bps") < 3.3) & (pl.col("avg_dur_3bps") < 2.5)).alias("is_HighVelocity"),
        ((pl.col("avg_dur_5bps").is_between(3.3, 4.3)) & (pl.col("avg_dur_3bps").is_between(2.0, 2.5))).alias("is_MeanReversion"),
        ((pl.col("avg_dur_5bps") > 7.0) | (pl.col("avg_dur_3bps") > 4.0)).alias("is_StickyChop"),
        ((pl.col("avg_dur_5bps").is_between(5.5, 7.0)) & (pl.col("avg_dur_3bps").is_between(3.0, 3.9))).alias("is_SlowDiffusion"),
    ])
    
    # Join Labels
    labels_df = pl.read_parquet("data/processed/structural_labels.parquet")
    df = df.join(labels_df, on=["pair", "timestamp"], how="left")
    
    check_years = [2022, 2023, 2024, 2025]
    
    results = []
    
    print(f"\n{'Year':>6} | {'Count':>6} | {'WR':>8} | {'Alpha (BPS)':>12}")
    print("-" * 40)
    
    for year in check_years:
        # 1. Define Training Window
        train_cutoff = datetime(year, 1, 1, tzinfo=timezone.utc)
        train_df = df.filter(pl.col("timestamp") < train_cutoff)
        
        # 2. Train Models
        models = train_for_window(train_df, year)
        
        # 3. Audit Target Year
        count, wr, alpha = audit_year(year, df, models, th=0.52)
        
        results.append((year, count, wr, alpha))
        
        print(f"{year:6d} | {count:6d} | {wr:8.2%} | {alpha:12.2f}")
        
    print("-" * 40)
    total_alpha = sum(r[3] for r in results)
    print(f"Total WFO Alpha: {total_alpha:,.2f} BPS")

if __name__ == "__main__":
    run_wfo()
