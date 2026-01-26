
import polars as pl
import pandas as pd
import numpy as np
import os
import sys
import joblib

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
    import src.core.titan_config as cfg
except ImportError:
    print("Run from root")
    sys.exit(1)

def estimate_yearly_volume():
    print("=== ANNUAL PORTFOLIO CAPACITY AUDIT (Full Ensemble) ===")
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Models
    models = {}
    for m_cfg in cfg.MODELS:
        models[m_cfg['name']] = joblib.load(os.path.join("models/production_cascade", m_cfg['file']))
    
    # Profitable Portfolio (Tier 1 & 2)
    profitable_pairs = ['EURUSD', 'USDJPY', 'EURJPY', 'GBPUSD', 'AUDUSD', 'NZDUSD', 'USDCHF', 'EURCHF']

    # Compare Thresholds (Full Ensemble)
    def count_trades(year, threshold):
        y_pdf = df.filter((pl.col('timestamp') >= pd.to_datetime(f"{year}-01-01").tz_localize("UTC")) & 
                          (pl.col('timestamp') < pd.to_datetime(f"{year+1}-01-01").tz_localize("UTC"))).to_pandas()
        y_pdf = y_pdf[y_pdf['pair'].isin(profitable_pairs)].copy()
        for name, model in models.items():
            feats = model.feature_name_
            y_pdf[f'prob_{name}'] = model.predict_proba(y_pdf[feats].fillna(0))[:, 1]
        
        y_h_vel = (y_pdf['avg_dur_5bps'] <= 3.3) & (y_pdf['avg_dur_3bps'] <= 2.5)
        y_m_rev = (y_pdf['avg_dur_5bps'] > 3.3) & (y_pdf['avg_dur_5bps'] <= 4.3)
        y_pip = y_pdf['pair'].apply(lambda x: 0.01 if 'JPY' in x else 0.0001)
        y_spread = (y_pdf['avg_spread'] / y_pip <= 1.2)
        
        v10 = y_h_vel & y_spread & (y_pdf['prob_vel_10'] >= threshold)
        v5 = y_h_vel & y_spread & (y_pdf['prob_vel_5'] >= threshold)
        r5 = y_m_rev & y_spread & (y_pdf['prob_rev_5'] >= threshold)
        
        return v10.sum() + v5.sum() + r5.sum()

    print(f"\nAnnual Projection (Tier 1/2 Universe):")
    for year in [2024, 2025]:
        v_low = count_trades(year, 0.52)
        v_high = count_trades(year, 0.60)
        print(f"{year}:")
        print(f"  - @ 0.52 Threshold: {v_low} trades (~{v_low/52:.1f}/wk)")
        print(f"  - @ 0.60 Threshold: {v_high} trades (~{v_high/52:.1f}/wk)")

if __name__ == "__main__":
    estimate_yearly_volume()
