
import polars as pl
import pandas as pd
import joblib
import numpy as np
import os
import sys
from datetime import datetime, timezone
import json

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
    from src.strategy.news_filter import NewsFilter
except ImportError:
    print("Run from root")
    sys.exit(1)

def calibration_sweep_structural():
    print("=== REGIME-ROUTER STRUCTURAL CALIBRATION SWEEP (2025 OOS) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # 1. DEFINE REGIMES
    print("Applying Regime Logic...")
    df = df.with_columns([
        ((pl.col("avg_dur_5bps") < 3.3) & (pl.col("avg_dur_3bps") < 2.5)).alias("is_HighVelocity"),
        ((pl.col("avg_dur_5bps").is_between(3.3, 4.3)) & (pl.col("avg_dur_3bps").is_between(2.0, 2.5))).alias("is_MeanReversion"),
        ((pl.col("avg_dur_5bps") > 7.0) | (pl.col("avg_dur_3bps") > 4.0)).alias("is_StickyChop"),
        ((pl.col("avg_dur_5bps").is_between(5.5, 7.0)) & (pl.col("avg_dur_3bps").is_between(3.0, 3.9))).alias("is_SlowDiffusion"),
    ])
    
    # Load Structural Labels & Targets
    labels_df = pl.read_parquet("data/processed/structural_labels.parquet")
    df = df.join(labels_df, on=["pair", "timestamp"], how="left")
    
    # FILTER FOR 2025
    start_dt = datetime(2025, 1, 1, tzinfo=timezone.utc)
    end_dt = datetime(2026, 1, 1, tzinfo=timezone.utc)
    
    audit_df = df.filter((pl.col('timestamp') >= start_dt) & (pl.col('timestamp') < end_dt))
    
    # News Filter
    nf = NewsFilter()
    audit_df = nf.apply_filter(audit_df)
    audit_df = audit_df.filter(pl.col('news_restricted') == False)
    
    pdf = audit_df.to_pandas()
    print(f"Eval Rows: {len(pdf):,}")
    
    # 2. CONFIG: Structural Multi-Scale Fleet
    specialists = [
        {"pair": "EURGBP", "regime": "is_MeanReversion", "lookback": 25, "model": "eurgbp_meanrev_st25"},
        {"pair": "GBPUSD", "regime": "is_HighVelocity",  "lookback": 25, "model": "gbpusd_highvel_st25"},
        {"pair": "EURUSD", "regime": "is_HighVelocity",  "lookback": 25, "model": "eurusd_highvel_st25"},
        {"pair": "USDJPY", "regime": "is_SlowDiffusion", "lookback": 25, "model": "usdjpy_slowdiff_st25"},
        {"pair": "USDCAD", "regime": "is_HighVelocity",  "lookback": 25, "model": "usdcad_highvel_st25"},
        {"pair": "EURUSD", "regime": "is_HighVelocity",  "lookback": 10, "model": "eurusd_highvel_st10"},
        {"pair": "USDJPY", "regime": "is_SlowDiffusion", "lookback": 10, "model": "usdjpy_slowdiff_st10"},
    ]
    
    feature_cols = None
    results = []
    
    # 3. SWEEP LOOP
    for spec in specialists:
        pair = spec['pair']
        regime = spec['regime']
        N = spec['lookback']
        model_name = spec['model']
        
        print(f"\nScanning: {model_name} ({pair} in {regime}, N={N})...")
        
        # Load Models
        try:
            m_buy = joblib.load(f"models/router/{model_name}_buy.joblib")
            m_sell = joblib.load(f"models/router/{model_name}_sell.joblib")
        except:
            print(f"  Model files not found for {model_name}. Skipping.")
            continue
            
        if feature_cols is None:
            feature_cols = m_buy.feature_name_
            
        # Get Data Subset
        mask = (pdf['pair'] == pair) & (pdf[regime] == True)
        subset = pdf.loc[mask]
        
        if len(subset) == 0: continue
            
        X = subset[feature_cols].fillna(0)
        probs_buy = m_buy.predict_proba(X)[:, 1]
        probs_sell = m_sell.predict_proba(X)[:, 1]
        
        # Dynamic Targets
        target_up_col = f"target_up_{N}"
        target_dn_col = f"target_dn_{N}"
        label_buy_col = f"buy_label_st{N}"
        label_sell_col = f"sell_label_st{N}"
        
        # Convert to BPS (approx)
        curr_price = 1.0
        if "JPY" in pair: curr_price = 150.0
        
        # Sweep Thresholds
        for th in np.arange(0.50, 0.60, 0.005):
            # Buy PnL
            buy_mask = probs_buy > th
            if buy_mask.sum() > 0:
                b_res = subset.loc[buy_mask, label_buy_col]
                b_tgts = subset.loc[buy_mask, target_up_col] / curr_price * 10000
                b_wins = (b_res == 1.0).sum()
                b_pnl = (b_tgts * (b_res == 1.0)).sum() - (b_tgts * (b_res == 0.0)).sum() - (b_res == 2.0).sum() * 2
            else:
                b_wins, b_pnl = 0, 0
                
            # Sell PnL
            sell_mask = probs_sell > th
            if sell_mask.sum() > 0:
                s_res = subset.loc[sell_mask, label_sell_col]
                s_tgts = subset.loc[sell_mask, target_dn_col] / curr_price * 10000
                s_wins = (s_res == 1.0).sum()
                s_pnl = (s_tgts * (s_res == 1.0)).sum() - (s_tgts * (s_res == 0.0)).sum() - (s_res == 2.0).sum() * 2
            else:
                s_wins, s_pnl = 0, 0
                
            pnl = b_pnl + s_pnl
            trades = buy_mask.sum() + sell_mask.sum()
            completed = b_wins + (b_res == 0.0).sum() + s_wins + (s_res == 0.0).sum() if trades > 0 else 0
            wr = (b_wins + s_wins) / completed if completed > 0 else 0
            
            results.append({
                'Model': model_name,
                'N': N,
                'Threshold': th,
                'Trades': trades,
                'PnL': pnl,
                'WR': wr
            })
            
    # 4. REPORT
    res_df = pd.DataFrame(results)
    if not res_df.empty:
        print("\n=== OPTIMAL STRUCTURAL CONFIGURATION ===")
        best_rows = res_df.loc[res_df.groupby("Model")["PnL"].idxmax()]
        print(best_rows[['Model', 'N', 'Threshold', 'Trades', 'WR', 'PnL']].to_string(index=False))
        
        config = {}
        for _, row in best_rows.iterrows():
            config[row['Model']] = {"threshold": float(row['Threshold']), "lookback": int(row['N'])}
        
        with open("models/router/optimal_thresholds_structural.json", "w") as f:
            json.dump(config, f, indent=4)
        print("\nOptimal thresholds saved to models/router/optimal_thresholds_structural.json")

if __name__ == "__main__":
    calibration_sweep_structural()
