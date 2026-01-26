
import polars as pl
import pandas as pd
import numpy as np
import sys
import os
import joblib

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
    from src.forge.mrm_parallel import ParallelMRMReporter
    import src.core.titan_config as cfg
except ImportError:
    print("Run from root")
    sys.exit(1)

def parity_sweep():
    print("=== 1:1 PARITY SWEEP: RECOVERING 70% IN 2025 ===")
    trainer = TitanTrainer()
    df = trainer.load_data()
    pdf = df.filter(pl.col('timestamp') >= pd.to_datetime("2025-01-01").tz_localize("UTC")).to_pandas()
    
    model_dir = "models/production_cascade"
    m_name = "vel_10"
    m_cfg = next((m for m in cfg.MODELS if m['name'] == m_name), None)
    model = joblib.load(os.path.join("models/production_cascade", m_cfg['file']))
    
    # Grid
    thresholds = [0.52, 0.55, 0.58, 0.60]
    efficiencies = [0.0, 0.001, 0.002, 0.003, 0.004, 0.005]
    
    # Features & Probs once
    feats = model.feature_name_
    probs = model.predict_proba(pdf[feats].fillna(0))[:, 1]
    
    # Path Scoring logic (The truth)
    # We use the Label column for SPEED
    label_col = 'buy_label_10'
    
    rows = []
    
    for t in thresholds:
        for eff in efficiencies:
            # 1:1 Regime Logic
            mask = (pdf['avg_dur_5bps'] <= 3.3) & (pdf['avg_dur_3bps'] <= 2.5)
            # 1:1 Spread Logic
            pip_val = pdf['pair'].apply(lambda x: 0.01 if 'JPY' in x else 0.0001)
            spread_pips = pdf['avg_spread'] / pip_val
            mask &= (spread_pips <= 1.2)
            
            # Application
            final_mask = mask & (probs >= t) & (pdf['efficiency_ratio_30m'] >= eff)
            
            subset = pdf[final_mask]
            if len(subset) == 0: continue
            
            wr = (subset[label_col] == 1).mean()
            rows.append({
                'T': t,
                'Eff': eff,
                'WR': wr,
                'Trades': len(subset)
            })
            
    res = pd.DataFrame(rows)
    print(res.sort_values('WR', ascending=False).to_markdown())

if __name__ == "__main__":
    parity_sweep()
