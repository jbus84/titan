
import polars as pl
import pandas as pd
import joblib
import numpy as np
import os
import sys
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

def load_wfo_models_for_year(year):
    """Load pre-trained WFO models for a specific test year."""
    model_dir = f"models/wfo/{year}"
    if not os.path.exists(model_dir):
        print(f"  WARNING: Model dir {model_dir} not found. Skipping {year}.")
        return None

    # Fleet Config (Same as training)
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
        model_name_base = f"{pair.lower()}_{reg_col.split('_')[1].lower()}_st{N}"
        path_buy = f"{model_dir}/{model_name_base}_buy.joblib"
        path_sell = f"{model_dir}/{model_name_base}_sell.joblib"
        
        if os.path.exists(path_buy) and os.path.exists(path_sell):
            models[model_name_base] = {
                'buy': joblib.load(path_buy),
                'sell': joblib.load(path_sell)
            }
    
    return models

def audit_year_sensitivity(target_year, df, models, trainer, thresholds):
    """Audit a single year across multiple thresholds."""
    
    # Filter for target year
    start_dt = datetime(target_year, 1, 1, tzinfo=timezone.utc)
    end_dt = datetime(target_year + 1, 1, 1, tzinfo=timezone.utc)
    audit_df = df.filter((pl.col("timestamp") >= start_dt) & (pl.col("timestamp") < end_dt))
    
    # News Filter
    nf = NewsFilter()
    audit_df = nf.apply_filter(audit_df)
    audit_df = audit_df.filter(pl.col('news_restricted') == False)
    
    # Pre-calculate probabilities for all rows to speed up sweep
    router_map = {
        "EURGBP": "eurgbp_meanreversion_st100",
        "GBPUSD": "gbpusd_highvelocity_st100",
        "EURUSD": "eurusd_highvelocity_st100",
        "USDJPY": "usdjpy_slowdiffusion_st100",
        "USDCAD": "usdcad_highvelocity_st100",
        "USDCHF": "usdchf_stickychop_st100"
    }
    
    N = 100
    target_up_col = f"target_up_{N}"
    target_dn_col = f"target_dn_{N}"
    
    # Collect all potential signals with probabilities
    base_signals = []
    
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
        
        # Features
        feature_cols = trainer.feature_cols
        # Handle matching
        missing = [c for c in feature_cols if c not in pdf.columns]
        if missing:
             feature_cols = [c for c in feature_cols if c in pdf.columns]
             
        X = pdf[feature_cols].fillna(0)
        
        probs_buy = models[model_base]['buy'].predict_proba(X)
        probs_sell = models[model_base]['sell'].predict_proba(X)
        
        for row, p_buy, p_sell in zip(pdf.itertuples(), probs_buy, probs_sell):
            t_up = getattr(row, target_up_col)
            t_dn = getattr(row, target_dn_col)
            skew = max(t_up, t_dn) / min(t_up, t_dn + 1e-9)
            if skew > 1.5: continue
            
            # Store raw probs
            base_signals.append({
                'pair': pair, 
                'time': row.timestamp, 
                'price': row.close,
                'p_win_b': p_buy[1],
                'p_loss_b': p_buy[0],
                'p_win_s': p_sell[1],
                'p_loss_s': p_sell[0],
                'row': row,
                'yyyymm': row.timestamp.strftime('%Y%m')
            })
            
    # Now Sweep Thresholds
    results = {}
    
    for th in thresholds:
        candidates = []
        barrier_inf = 1000.0
        
        for sig in base_signals:
            # INVERSE LOGIC
            # Buy -> SELL
            if (sig['p_win_b'] > th) and (sig['p_loss_s'] > th):
                candidates.append({
                    'pair': sig['pair'], 'time': sig['time'], 'price': sig['price'],
                    'type': 'SELL', 
                    'tp': barrier_inf, 'sl': barrier_inf, 
                    'timeout_hours': N/4.0, 'yyyymm': sig['yyyymm']
                })
            # Sell -> BUY
            elif (sig['p_win_s'] > th) and (sig['p_loss_b'] > th):
                candidates.append({
                    'pair': sig['pair'], 'time': sig['time'], 'price': sig['price'],
                    'type': 'BUY', 
                    'tp': barrier_inf, 'sl': barrier_inf, 
                    'timeout_hours': N/4.0, 'yyyymm': sig['yyyymm']
                })
        
        if not candidates:
            results[th] = 0.0
            continue
            
        trades = precompute_trade_outcomes(candidates)
        if not trades:
            results[th] = 0.0
            continue
            
        net_bps = [t['gross_pnl_bps'] - 0.5 for t in trades]
        total_alpha = sum(net_bps)
        results[th] = total_alpha
        
    return results

def run_sensitivity():
    print("=== TITAN WFO THRESHOLD SENSITIVITY (2022-2025) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Add Regime Columns
    df = df.with_columns([
        ((pl.col("avg_dur_5bps") < 3.3) & (pl.col("avg_dur_3bps") < 2.5)).alias("is_HighVelocity"),
        ((pl.col("avg_dur_5bps").is_between(3.3, 4.3)) & (pl.col("avg_dur_3bps").is_between(2.0, 2.5))).alias("is_MeanReversion"),
        ((pl.col("avg_dur_5bps") > 7.0) | (pl.col("avg_dur_3bps") > 4.0)).alias("is_StickyChop"),
        ((pl.col("avg_dur_5bps").is_between(5.5, 7.0)) & (pl.col("avg_dur_3bps").is_between(3.0, 3.9))).alias("is_SlowDiffusion"),
    ])
    
    labels_df = pl.read_parquet("data/processed/structural_labels.parquet")
    df = df.join(labels_df, on=["pair", "timestamp"], how="left")
    
    years = [2022, 2023, 2024, 2025]
    thresholds = [0.52, 0.54, 0.56, 0.58, 0.60]
    
    # Store matrix: Year -> Threshold -> Alpha
    matrix = {}
    
    for year in years:
        print(f"Auditing {year}...")
        models = load_wfo_models_for_year(year)
        if models is None: continue
        
        res = audit_year_sensitivity(year, df, models, trainer, thresholds)
        matrix[year] = res
        
    print("\n=== SENSITIVITY MATRIX (Net Alpha BPS) ===")
    header = f"{'Year':<6} | " + " | ".join([f"{th:.2f}" for th in thresholds])
    print(header)
    print("-" * len(header))
    
    for year in years:
        row_str = f"{year:<6} | "
        for th in thresholds:
            val = matrix.get(year, {}).get(th, 0.0)
            row_str += f"{val:9.0f} | "
        print(row_str)

if __name__ == "__main__":
    run_sensitivity()
