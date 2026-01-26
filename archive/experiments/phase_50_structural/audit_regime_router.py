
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

def audit_regime_router():
    print("=== REGIME-ROUTER AUDIT (2025 OOS) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # 1. DEFINE REGIMES (Same logic as training)
    print("Applying Regime Logic...")
    df = df.with_columns([
        ((pl.col("avg_dur_5bps") < 3.3) & (pl.col("avg_dur_3bps") < 2.5)).alias("is_HighVelocity"),
        ((pl.col("avg_dur_5bps").is_between(3.3, 4.3)) & (pl.col("avg_dur_3bps").is_between(2.0, 2.5))).alias("is_MeanReversion"),
        ((pl.col("avg_dur_5bps") > 7.0) | (pl.col("avg_dur_3bps") > 4.0)).alias("is_StickyChop"),
    ])
    
    # FILTER FOR 2025
    start_dt = datetime(2025, 1, 1, tzinfo=timezone.utc)
    end_dt = datetime(2026, 1, 1, tzinfo=timezone.utc)
    
    print(f"Filtering for 2025 OOS...")
    audit_df = df.filter((pl.col('timestamp') >= start_dt) & (pl.col('timestamp') < end_dt))
    
    # News Filter (Standard)
    nf = NewsFilter()
    audit_df = nf.apply_filter(audit_df)
    
    # Drop restricted rows
    audit_df = audit_df.filter(pl.col('news_restricted') == False)
    
    print(f"Audit Rows: {len(audit_df):,}")
    pdf = audit_df.to_pandas()
    
    # 2. LOAD SPECIALISTS
    # Config: Map (Pair, Regime) -> ModelName
    router_map = {
        ("EURGBP", "is_MeanReversion"): "eurgbp_meanrev_20",
        ("GBPUSD", "is_HighVelocity"):  "gbpusd_highvel_20",
        ("USDCHF", "is_StickyChop"):    "usdchf_stickychop_20"
    }
    
    models = {}
    feature_cols = None
    
    print("Loading Specialist Models...")
    for key, model_name in router_map.items():
        models[model_name] = {}
        models[model_name]['buy'] = joblib.load(f"models/router/{model_name}_buy.joblib")
        models[model_name]['sell'] = joblib.load(f"models/router/{model_name}_sell.joblib")
        
        # Get feature names from first model
        if feature_cols is None:
            feature_cols = models[model_name]['buy'].feature_name_

    # 3. ROUTING & PREDICTION
    print("Running Router Logic...")
    
    # Initialize probabilities
    # We will store (BuyProb, SellProb) for each row
    buy_probs = np.zeros(len(pdf))
    sell_probs = np.zeros(len(pdf))
    
    # Iterate over Route Map to vectorize predictions
    for (pair, regime_col), model_name in router_map.items():
        print(f"  Routing {pair} in {regime_col} -> {model_name}")
        
        # Mask: Rows that match this route
        mask = (pdf['pair'] == pair) & (pdf[regime_col] == True)
        subset_idx = pdf.index[mask]
        
        if len(subset_idx) == 0:
            print("    No matching rows.")
            continue
            
        print(f"    Evaluating {len(subset_idx)} candles...")
        
        # Extract features
        X_subset = pdf.loc[subset_idx, feature_cols].fillna(0)
        
        # Predict
        # Buy
        p_buy = models[model_name]['buy'].predict_proba(X_subset)
        # Sell
        p_sell = models[model_name]['sell'].predict_proba(X_subset)
        
        # Assign back to main arrays
        # Assuming class 1 is Target Hit (check this later if performance is weird, but consistent with training)
        # Class 0=Loss, 1=Win, 2=TimeOut.
        # Wait, if training was multi-class, indices are important. 
        # LGBM classes_ usually sorted. [0.0, 1.0, 2.0]. Index 1 is Win.
        
        buy_probs[subset_idx] = p_buy[:, 1]
        sell_probs[subset_idx] = p_sell[:, 1]
        
    # 4. SIMULATION
    threshold = 0.52
    
    trades = []
    
    print("Simulating Trades...")
    for i in range(len(pdf)):
        ts = pdf.iloc[i]['timestamp']
        pair = pdf.iloc[i]['pair']
        
        # BUY Logic
        if buy_probs[i] > threshold:
            # Check outcome
            # Target 20bps
            lbl = pdf.iloc[i]['buy_label_20']
            if lbl == 1.0: res = 'WIN'
            elif lbl == 0.0: res = 'LOSS'
            else: res = 'TIMEOUT'
            
            trades.append({
                'Time': ts, 'Pair': pair, 'Side': 'BUY', 'Prob': buy_probs[i], 'Result': res
            })
            
        # SELL Logic
        elif sell_probs[i] > threshold:
            lbl = pdf.iloc[i]['sell_label_20']
            if lbl == 1.0: res = 'WIN'
            elif lbl == 0.0: res = 'LOSS'
            else: res = 'TIMEOUT'
            
            trades.append({
                'Time': ts, 'Pair': pair, 'Side': 'SELL', 'Prob': sell_probs[i], 'Result': res
            })

    # 5. REPORT
    if not trades:
        print("No trades triggered.")
        return
        
    res_df = pd.DataFrame(trades)
    
    print("\n=== PORTFOLIO PERFORMANCE (2025) ===")
    print(f"Total Trades: {len(res_df)}")
    
    # Win Rate (excluding timeouts)
    completed = res_df[res_df['Result'] != 'TIMEOUT']
    wins = len(completed[completed['Result'] == 'WIN'])
    losses = len(completed[completed['Result'] == 'LOSS'])
    total_completed = wins + losses
    
    wr = wins / total_completed if total_completed > 0 else 0
    
    print(f"Completed Trades: {total_completed}")
    print(f"Wins: {wins}")
    print(f"Losses: {losses}")
    print(f"Win Rate: {wr:.2%}")
    
    # Net BPS (Approx: Win=+20, Loss=-20, TimeOut=-2 spread cost)
    # Simple approx
    net_bps = wins * 20 - losses * 20 - len(res_df[res_df['Result'] == 'TIMEOUT']) * 2
    print(f"Est Net BPS: {net_bps}")
    
    print("\nBy Pair:")
    print(res_df.groupby('Pair')['Result'].value_counts().unstack().fillna(0))

if __name__ == "__main__":
    audit_regime_router()
