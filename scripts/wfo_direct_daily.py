
import polars as pl
import pandas as pd
import joblib
import numpy as np
import os
import sys
import shutil
from datetime import datetime, timezone
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
    from src.strategy.news_filter import NewsFilter
    from src.strategy.ftmo_sim import precompute_trade_outcomes
except ImportError:
    print("Run from root")
    sys.exit(1)

def train_direct_fleet(train_df, year):
    """Train the N=100 Direct Fleet on data prior to 'year'."""
    print(f"  Training Direct Fleet on data < {year} ({len(train_df)} rows)...")
    
    # Specialist Fleet Configuration (Pair, Regime, Horizon)
    fleet_config = [
        ("EURGBP", "is_MeanReversion", 100),
        ("GBPUSD", "is_HighVelocity",  100),
        ("EURUSD", "is_HighVelocity",  100),
        ("USDJPY", "is_SlowDiffusion", 100),
        ("USDCAD", "is_HighVelocity",  100),
        ("USDCHF", "is_StickyChop",    100),
    ]
    
    output_dir = f"models/wfo_direct/{year}"
    os.makedirs(output_dir, exist_ok=True)
    
    trainer = TitanTrainer()
    models = {}
    
    for pair, reg_col, N in fleet_config:
        model_name_buy = f"{pair.lower()}_direct_st{N}_buy"
        model_name_sell = f"{pair.lower()}_direct_st{N}_sell"
        
        # Filter for Pair + Regime
        mask = (train_df["pair"] == pair) & (train_df[reg_col] == True)
        pdf = train_df.filter(mask).to_pandas()
        
        if len(pdf) < 1000:
            print(f"    Skipping {pair}: Not enough data ({len(pdf)})")
            continue
            
        feature_cols = trainer.feature_cols
        
        # Strict intersection
        feature_cols = [c for c in feature_cols if c in pdf.columns]
        
        X = pdf[feature_cols].fillna(0)
        
        # Targets: Path Independent Labels (1=Win, 0=Loss, 2=Neutral)
        # We only train on 1 vs 0? Or 1 vs Rest?
        # Standard logic: Multiclass or Binary (1 vs 0)?
        # Our labels are 0, 1, 2. 
        # LGBMClassifier handles multiclass automatically if y has >2 unique values.
        # But we want Probability of WIN (Class 1).
        
        # Targets: Triple Barrier Labels (1=Win, 0=Loss, 2=Neutral)
        y_buy = pdf[f"buy_label_st{N}"]
        y_sell = pdf[f"sell_label_st{N}"]
        
        # Train Buy
        clf_buy = LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
        clf_buy.fit(X, y_buy)
        joblib.dump(clf_buy, f"{output_dir}/{model_name_buy}.joblib")
        
        # Train Sell
        clf_sell = LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
        clf_sell.fit(X, y_sell)
        joblib.dump(clf_sell, f"{output_dir}/{model_name_sell}.joblib")
        
        models[f"{pair.lower()}_{reg_col.split('_')[1].lower()}_st{N}"] = {'buy': clf_buy, 'sell': clf_sell}
        
    return models

def audit_direct_year(target_year, df, models, th=0.52):
    """Audit the Direct models on the specific year."""
    print(f"  Auditing {target_year}...")
    
    start_dt = datetime(target_year, 1, 1, tzinfo=timezone.utc)
    end_dt = datetime(target_year + 1, 1, 1, tzinfo=timezone.utc)
    
    audit_df = df.filter((pl.col("timestamp") >= start_dt) & (pl.col("timestamp") < end_dt))
    
    nf = NewsFilter()
    audit_df = nf.apply_filter(audit_df)
    audit_df = audit_df.filter(pl.col('news_restricted') == False)
    
    candidates = []
    N = 100
    
    # Router Map (Consistent with Specialist architecture)
    router_map = {
        "EURGBP": "eurgbp_meanreversion_st100",
        "GBPUSD": "gbpusd_highvelocity_st100",
        "EURUSD": "eurusd_highvelocity_st100",
        "USDJPY": "usdjpy_slowdiffusion_st100",
        "USDCAD": "usdcad_highvelocity_st100",
        "USDCHF": "usdchf_stickychop_st100"
    }
    
    for pair, model_base in router_map.items():
        if model_base not in models: continue
        model_pair = models[model_base]
        
        # Regime Logic for Gating
        if "highvelocity" in model_base: reg_col = "is_HighVelocity"
        elif "meanreversion" in model_base: reg_col = "is_MeanReversion"
        elif "slowdiffusion" in model_base: reg_col = "is_SlowDiffusion"
        elif "stickychop" in model_base: reg_col = "is_StickyChop"
        else: reg_col = "is_HighVelocity"
        
        mask = (audit_df['pair'] == pair) & (audit_df[reg_col] == True)
        pdf = audit_df.filter(mask).to_pandas()
        
        if len(pdf) == 0: continue
        
        feature_cols = model_pair['buy'].feature_name_
        X = pdf[feature_cols].fillna(0)
        
        # Predict Prob of Class 1 (Win) and Class 0 (Loss)
        classes_b = model_pair['buy'].classes_
        try:
            idx_1_b = np.where(classes_b == 1)[0][0]
            idx_0_b = np.where(classes_b == 0)[0][0]
        except IndexError:
            continue # Model too imbalanced
        
        classes_s = model_pair['sell'].classes_
        try:
            idx_1_s = np.where(classes_s == 1) [0][0]
            idx_0_s = np.where(classes_s == 0) [0][0]
        except IndexError:
            continue # Model too imbalanced
        
        probs_buy = model_pair['buy'].predict_proba(X)
        probs_sell = model_pair['sell'].predict_proba(X)
        
        for row, p_b, p_s in zip(pdf.itertuples(), probs_buy, probs_sell):
            
            p1_buy = p_b[idx_1_b] # Prop Win Buy
            p0_sell = p_s[idx_0_s] # Prob Loss Sell (Confirmation for UP)
            
            p1_sell = p_s[idx_1_s] # Prob Win Sell
            p0_buy = p_b[idx_0_b] # Prob Loss Buy (Confirmation for DOWN)
            
            barrier_inf = 1000.0
            
            # DIRECT CONSENSUS LOGIC
            # If Buy Model expects Win AND Sell Model expects Loss -> BUY (UP)
            if (p1_buy > th) and (p0_sell > th):
                candidates.append({
                    'pair': pair, 'time': row.timestamp, 'price': row.close,
                    'type': 'BUY', 
                    'tp': barrier_inf, 'sl': barrier_inf, 
                    'timeout_hours': N/4.0, 'yyyymm': row.timestamp.strftime('%Y%m')
                })
            
            # If Sell Model expects Win AND Buy Model expects Loss -> SELL (DOWN)
            elif (p1_sell > th) and (p0_buy > th):
                candidates.append({
                    'pair': pair, 'time': row.timestamp, 'price': row.close,
                    'type': 'SELL', 
                    'tp': barrier_inf, 'sl': barrier_inf, 
                    'timeout_hours': N/4.0, 'yyyymm': row.timestamp.strftime('%Y%m')
                })
                
    if not candidates:
        print(f"  {target_year}: No signals.")
        return 0, 0, 0
        
    trades = precompute_trade_outcomes(candidates)
    if not trades:
        print(f"  {target_year}: No trades executed.")
        return 0, 0, 0
        
    net_bps = [t['gross_pnl_bps'] - 0.5 for t in trades]
    total_alpha = sum(net_bps)
    win_rate = (np.array(net_bps) > 0).mean()
    
    return len(trades), win_rate, total_alpha

def run_wfo_direct():
    print("=== DIRECT ALPHA WFO (Phase 85) ===")
    print("Model: N=100 Daily Direct")
    print("Features: Smart Volatility + Macro + Restore Phase 78")
    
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
        train_cutoff = datetime(year, 1, 1, tzinfo=timezone.utc)
        train_df = df.filter(pl.col("timestamp") < train_cutoff)
        
        models = train_direct_fleet(train_df, year)
        count, wr, alpha = audit_direct_year(year, df, models, th=0.52)
        
        results.append((year, count, wr, alpha))
        print(f"{year:6d} | {count:6d} | {wr:8.2%} | {alpha:12.2f}")
        
    print("-" * 40)
    total_alpha = sum(r[3] for r in results)
    print(f"Total Direct Alpha: {total_alpha:,.2f} BPS")

if __name__ == "__main__":
    run_wfo_direct()
