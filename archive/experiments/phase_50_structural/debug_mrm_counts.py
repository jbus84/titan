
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
    import src.core.titan_config as cfg
except ImportError:
    print("Run from root")
    sys.exit(1)

def debug_counts():
    print("=== DEBUG: Signal Count Mismatch ===")
    trainer = TitanTrainer()
    df = trainer.load_data()
    pdf = df.filter(pl.col('timestamp') >= pd.to_datetime("2025-01-01").tz_localize("UTC")).to_pandas()
    
    m_name = "vel_10"
    m_cfg = next((m for m in cfg.MODELS if m['name'] == m_name), None)
    model = joblib.load(os.path.join("models/production_cascade", m_cfg['file']))
    
    # 1. Study Logic
    regime = m_cfg['regime']
    base_mask = (pdf['avg_dur_5bps'] <= regime.get('dur_5bps_max', 3.3)) & \
                (pdf['avg_dur_3bps'] <= regime.get('dur_3bps_max', 2.5))
    pip_val = pdf['pair'].apply(lambda x: 0.01 if 'JPY' in x else 0.0001)
    spread_pips = pdf['avg_spread'] / pip_val
    base_mask &= (spread_pips <= 1.2)
    
    eff_gate = (pdf['efficiency_ratio_30m'] >= 0.005)
    
    feats = model.feature_name_
    probs = model.predict_proba(pdf[feats].fillna(0))[:, 1]
    prob_gate = (probs >= 0.60)
    
    total_study = (base_mask & eff_gate & prob_gate).sum()
    print(f"Study Logic Signals: {total_study}")
    
    # Let's break down where they go
    print(f"  Regime Mask: {base_mask.sum()}")
    print(f"  Eff Gate: {eff_gate.sum()}")
    print(f"  Prob Gate: {prob_gate.sum()}")
    print(f"  Intersection: {total_study}")
    
    # Check JPY specifically
    jpy_mask = pdf['pair'].str.contains('JPY')
    print(f"  JPY Signals: {(base_mask & eff_gate & prob_gate & jpy_mask).sum()}")

if __name__ == "__main__":
    debug_counts()
