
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

def audit_regime_router_optimized():
    print("=== REGIME-ROUTER OPTIMIZED AUDIT (2025 OOS) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # 1. DEFINE REGIMES
    print("Applying Regime Logic...")
    df = df.with_columns([
        ((pl.col("avg_dur_5bps") < 3.3) & (pl.col("avg_dur_3bps") < 2.5)).alias("is_HighVelocity"),
        ((pl.col("avg_dur_5bps").is_between(3.3, 4.3)) & (pl.col("avg_dur_3bps").is_between(2.0, 2.5))).alias("is_MeanReversion"),
        ((pl.col("avg_dur_5bps").is_between(5.5, 7.0)) & (pl.col("avg_dur_3bps").is_between(3.0, 3.9))).alias("is_SlowDiffusion"),
    ])
    
    # FILTER FOR 2025 (Deployment)
    start_dt = datetime(2025, 1, 1, tzinfo=timezone.utc)
    end_dt = datetime(2026, 1, 1, tzinfo=timezone.utc)
    
    print(f"Filtering for 2025 OOS...")
    audit_df = df.filter((pl.col('timestamp') >= start_dt) & (pl.col('timestamp') < end_dt))
    
    # News Filter
    nf = NewsFilter()
    audit_df = nf.apply_filter(audit_df)
    audit_df = audit_df.filter(pl.col('news_restricted') == False)
    
    pdf = audit_df.to_pandas()
    print(f"Audit Rows: {len(pdf):,}")
    
    # 2. LOAD SPECIALISTS & THRESHOLDS
    # Map: (Pair, Regime) -> (ModelName, Threshold)
    router_map = {
        # Tier 1 (Core)
        ("EURGBP", "is_MeanReversion"): ("eurgbp_meanrev_20", 0.500),
        ("GBPUSD", "is_HighVelocity"):  ("gbpusd_highvel_20", 0.500),
        ("EURUSD", "is_HighVelocity"):  ("eurusd_highvel_20", 0.505),
        
        # Tier 2 (Expansion)
        ("USDJPY", "is_SlowDiffusion"): ("usdjpy_slowdiff_20", 0.515), # Sniper (+168 BPS)
        ("EURUSD", "is_MeanReversion"): ("eurusd_meanrev_20", 0.575), # Marginal (+86 BPS)
    }
    
    models = {}
    feature_cols = None
    
    print("Loading Specialist Models...")
    for key, (model_name, th) in router_map.items():
        if model_name not in models:
            models[model_name] = {}
            models[model_name]['buy'] = joblib.load(f"models/router/{model_name}_buy.joblib")
            models[model_name]['sell'] = joblib.load(f"models/router/{model_name}_sell.joblib")
            
            if feature_cols is None:
                feature_cols = models[model_name]['buy'].feature_name_

    # 3. ROUTING
    print("Running Router Logic...")
    
    # (Prob, Threshold)
    buy_probs = np.zeros(len(pdf))
    buy_thresholds = np.zeros(len(pdf)) 
    sell_probs = np.zeros(len(pdf))
    sell_thresholds = np.zeros(len(pdf))
    
    for (pair, regime_col), (model_name, th) in router_map.items():
        print(f"  Routing {pair} in {regime_col} -> {model_name} (Th={th})")
        
        mask = (pdf['pair'] == pair) & (pdf[regime_col] == True)
        subset_idx = pdf.index[mask]
        
        if len(subset_idx) == 0: continue
            
        X_subset = pdf.loc[subset_idx, feature_cols].fillna(0)
        
        p_buy = models[model_name]['buy'].predict_proba(X_subset)[:, 1]
        p_sell = models[model_name]['sell'].predict_proba(X_subset)[:, 1]
        
        buy_probs[subset_idx] = p_buy
        buy_thresholds[subset_idx] = th # Assign specific threshold
        
        sell_probs[subset_idx] = p_sell
        sell_thresholds[subset_idx] = th

    # 4. SIMULATION
    trades = []
    
    print("Simulating Trades...")
    for i in range(len(pdf)):
        ts = pdf.iloc[i]['timestamp']
        pair = pdf.iloc[i]['pair']
        
        # BUY Logic: Prob > Specific Threshold
        if buy_probs[i] > buy_thresholds[i] and buy_thresholds[i] > 0:
            lbl = pdf.iloc[i]['buy_label_20']
            if lbl == 1.0: res = 'WIN'
            elif lbl == 0.0: res = 'LOSS'
            else: res = 'TIMEOUT'
            
            trades.append({'Time': ts, 'Pair': pair, 'Side': 'BUY', 'Prob': buy_probs[i], 'Result': res})
            
        # SELL Logic
        elif sell_probs[i] > sell_thresholds[i] and sell_thresholds[i] > 0:
            lbl = pdf.iloc[i]['sell_label_20']
            if lbl == 1.0: res = 'WIN'
            elif lbl == 0.0: res = 'LOSS'
            else: res = 'TIMEOUT'
            
            trades.append({'Time': ts, 'Pair': pair, 'Side': 'SELL', 'Prob': sell_probs[i], 'Result': res})

    # 5. REPORT
    if not trades:
        print("No trades triggered.")
        return
        
    res_df = pd.DataFrame(trades)
    
    print("\n=== OPTIMIZED PORTFOLIO PERFORMANCE (2025) ===")
    print(f"Total Trades: {len(res_df)}")
    
    completed = res_df[res_df['Result'] != 'TIMEOUT']
    wins = len(completed[completed['Result'] == 'WIN'])
    losses = len(completed[completed['Result'] == 'LOSS'])
    total_completed = wins + losses
    
    wr = wins / total_completed if total_completed > 0 else 0
    timeouts = len(res_df[res_df['Result'] == 'TIMEOUT'])
    
    net_bps = wins * 20 - losses * 20 - timeouts * 2
    
    print(f"Win Rate: {wr:.2%} ({wins} W / {losses} L)")
    print(f"Timeouts: {timeouts}")
    print(f"Net BPS: {net_bps}")
    
    print("\nBy Pair:")
    pair_stats = res_df.groupby('Pair')['Result'].value_counts().unstack().fillna(0)
    print(pair_stats)
    
    # Calculate Net BPS per pair
    print("\nNet BPS per Pair:")
    for pair in pair_stats.index:
        w = pair_stats.loc[pair].get('WIN', 0)
        l = pair_stats.loc[pair].get('LOSS', 0)
        t = pair_stats.loc[pair].get('TIMEOUT', 0)
        bps = w * 20 - l * 20 - t * 2
        print(f"  {pair}: {bps} BPS")

if __name__ == "__main__":
    audit_regime_router_optimized()
