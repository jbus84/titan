
import os
import sys
import polars as pl
import pandas as pd
import joblib
import numpy as np
from datetime import datetime, timezone
from dateutil.relativedelta import relativedelta

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
except ImportError:
    print("Run from root")
    sys.exit(1)

def audit_threshold_variance():
    print("=== THRESHOLD STABILITY AUDIT (STRUCTURAL vs STATIC) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    labels_df = pl.read_parquet("data/processed/structural_labels.parquet")
    df = df.join(labels_df, on=["pair", "timestamp"], how="left")
    
    # Define a Representative Specialist
    pair = "EURUSD"
    N = 25
    model_name = "eurusd_highvel_st25"
    
    # Load Model
    m_buy = joblib.load(f"models/router/{model_name}_buy.joblib")
    m_sell = joblib.load(f"models/router/{model_name}_sell.joblib")
    features = m_buy.feature_name_
    
    # Filter for Pair
    pdf = df.filter(pl.col("pair") == pair).to_pandas()
    
    # Pre-predict
    X = pdf[features].fillna(0)
    pdf['prob_buy'] = m_buy.predict_proba(X)[:, 1]
    pdf['prob_sell'] = m_sell.predict_proba(X)[:, 1]
    
    label_buy = f"buy_label_st{N}"
    label_sell = f"sell_label_st{N}"
    target_up = f"target_up_{N}"
    target_dn = f"target_dn_{N}"
    
    # Monthly Calibration Sweep
    start_dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
    end_dt = datetime(2026, 1, 1, tzinfo=timezone.utc)
    
    history = []
    curr_dt = start_dt
    while curr_dt < end_dt:
        calib_start = curr_dt - relativedelta(months=6) # 6-month lookback
        calib_end = curr_dt
        
        cal_subset = pdf[(pdf['timestamp'] >= calib_start) & (pdf['timestamp'] < calib_end)]
        
        best_pnl = -1e9
        best_th = 0.50
        
        if len(cal_subset) > 100:
            for th in np.arange(0.50, 0.75, 0.005):
                # Simple PnL metric
                pnl = 0
                for side, prob_col, lbl_col, tgt_col in [('buy', 'prob_buy', label_buy, target_up), ('sell', 'prob_sell', label_sell, target_dn)]:
                    mask = cal_subset[prob_col] > th
                    if mask.any():
                        res = cal_subset.loc[mask, lbl_col]
                        tgts = cal_subset.loc[mask, tgt_col]
                        win = (res == 1.0).sum()
                        loss = (res == 0.0).sum()
                        to = (res == 2.0).sum()
                        pnl += (tgts * (res == 1.0)).sum() - (tgts * (res == 0.0)).sum() - to * 2
                
                if pnl > best_pnl:
                    best_pnl = pnl
                    best_th = th
            
            history.append({'Date': curr_dt, 'BestTh': best_th})
            
        curr_dt += relativedelta(months=1)
        
    res_df = pd.DataFrame(history)
    print("\nOptimal Threshold History (Structural):")
    print(res_df)
    
    std = res_df['BestTh'].std()
    mean = res_df['BestTh'].mean()
    print(f"\nMean Threshold: {mean:.4f}")
    print(f"Standard Deviation: {std:.4f}")
    
    if std < 0.01:
        print("\nVERDICT: THRESHOLDS ARE STABLE. DYNAMIC SLIDER IS LIKELY REDUNDANT.")
    else:
        print("\nVERDICT: THRESHOLDS ARE VOLATILE. DYNAMIC SLIDER IS STILL REQUIRED.")

if __name__ == "__main__":
    audit_threshold_variance()
