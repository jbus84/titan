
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

def run_audit(th, audit_df, router_map, models, N):
    candidates = []
    target_up_col = f"target_up_{N}"
    target_dn_col = f"target_dn_{N}"
    
    for pair, model_base in router_map.items():
        if "highvelocity" in model_base: reg_col = "is_HighVelocity"
        elif "meanreversion" in model_base: reg_col = "is_MeanReversion"
        elif "slowdiffusion" in model_base: reg_col = "is_SlowDiffusion"
        elif "stickychop" in model_base: reg_col = "is_StickyChop"
        else: reg_col = "is_HighVelocity"
        
        mask = (audit_df['pair'] == pair) & (audit_df[reg_col] == True)
        pdf = audit_df.filter(mask).to_pandas()
        if len(pdf) == 0: continue
        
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
            
            # INVERSE Logic
            if (p_win_b > th) and (p_loss_s > th):
                candidates.append({
                    'pair': pair, 'time': row.timestamp, 'price': row.close,
                    'type': 'SELL', 
                    'tp': barrier_inf, 'sl': barrier_inf, 
                    'timeout_hours': N/4.0, 'yyyymm': row.timestamp.strftime('%Y%m')
                })
            elif (p_win_s > th) and (p_loss_b > th):
                candidates.append({
                    'pair': pair, 'time': row.timestamp, 'price': row.close,
                    'type': 'BUY', 
                    'tp': barrier_inf, 'sl': barrier_inf, 
                    'timeout_hours': N/4.0, 'yyyymm': row.timestamp.strftime('%Y%m')
                })
                
    if not candidates:
        return th, 0, 0, 0
        
    trades = precompute_trade_outcomes(candidates)
    if not trades:
        return th, 0, 0, 0
        
    net_bps = [t['gross_pnl_bps'] - 0.5 for t in trades]
    total_alpha = sum(net_bps)
    win_rate = (np.array(net_bps) > 0).mean()
    
    return th, len(trades), win_rate, total_alpha

def sweep():
    print("=== TITAN INVERSE THRESHOLD SWEEP (N=100) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    N = 100
    df = df.with_columns([
        ((pl.col("avg_dur_5bps") < 3.3) & (pl.col("avg_dur_3bps") < 2.5)).alias("is_HighVelocity"),
        ((pl.col("avg_dur_5bps").is_between(3.3, 4.3)) & (pl.col("avg_dur_3bps").is_between(2.0, 2.5))).alias("is_MeanReversion"),
        ((pl.col("avg_dur_5bps") > 7.0) | (pl.col("avg_dur_3bps") > 4.0)).alias("is_StickyChop"),
        ((pl.col("avg_dur_5bps").is_between(5.5, 7.0)) & (pl.col("avg_dur_3bps").is_between(3.0, 3.9))).alias("is_SlowDiffusion"),
    ])
    
    labels_df = pl.read_parquet("data/processed/structural_labels.parquet")
    df = df.join(labels_df, on=["pair", "timestamp"], how="left")
    
    start_dt = datetime(2025, 1, 1, tzinfo=timezone.utc)
    audit_df = df.filter(pl.col('timestamp') >= start_dt)
    
    nf = NewsFilter()
    audit_df = nf.apply_filter(audit_df)
    audit_df = audit_df.filter(pl.col('news_restricted') == False)
    
    router_map = {
        "EURGBP": "eurgbp_meanreversion_st100",
        "GBPUSD": "gbpusd_highvelocity_st100",
        "EURUSD": "eurusd_highvelocity_st100",
        "USDJPY": "usdjpy_slowdiffusion_st100",
        "USDCAD": "usdcad_highvelocity_st100",
        "USDCHF": "usdchf_stickychop_st100"
    }
    
    models = {}
    for pair, model_base in router_map.items():
        models[model_base] = {
            'buy': joblib.load(f"models/production/v2_structural/{model_base}_buy.joblib"),
            'sell': joblib.load(f"models/production/v2_structural/{model_base}_sell.joblib")
        }
        
    thresholds = [0.50, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.57, 0.58, 0.59, 0.60]
    
    results = []
    print(f"{'Th':>5} | {'Count':>6} | {'WR':>8} | {'Alpha':>10}")
    print("-" * 40)
    
    for th in thresholds:
        res = run_audit(th, audit_df, router_map, models, N)
        results.append(res)
        print(f"{res[0]:5.2f} | {res[1]:6d} | {res[2]:8.2%} | {res[3]:10.2f}")

if __name__ == "__main__":
    sweep()
