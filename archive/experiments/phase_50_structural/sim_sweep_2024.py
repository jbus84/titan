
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

def sim_sweep_2024():
    print("=== SIMULATOR-BASED SWEEP: 2024 VALIDATION ===")
    trainer = TitanTrainer()
    df = trainer.load_data()
    # AUDIT 2024
    pdf = df.filter((pl.col('timestamp') >= pd.to_datetime("2024-01-01").tz_localize("UTC")) & 
                    (pl.col('timestamp') < pd.to_datetime("2025-01-01").tz_localize("UTC"))).to_pandas()
    
    m_name = "vel_10"
    m_cfg = next((m for m in cfg.MODELS if m['name'] == m_name), None)
    model = joblib.load(os.path.join("models/production_cascade", m_cfg['file']))
    
    thresholds = [0.55]
    efficiencies = [0.010]
    
    feats = model.feature_name_
    probs = model.predict_proba(pdf[feats].fillna(0))[:, 1]
    
    reporter = ParallelMRMReporter()
    
    base_mask = (pdf['avg_dur_5bps'] <= 3.3) & (pdf['avg_dur_3bps'] <= 2.5)
    pip_val = pdf['pair'].apply(lambda x: 0.01 if 'JPY' in x else 0.0001)
    base_mask &= (pdf['avg_spread'] / pip_val <= 1.2)
    
    for t in thresholds:
        for eff in efficiencies:
            mask = base_mask & (probs >= t) & (pdf['efficiency_ratio_30m'] >= eff)
            target_idx = np.where(mask)[0]
            if len(target_idx) == 0: continue
            
            sigs = [{'timestamp': row['timestamp'], 'pair': row['pair'], 'tp': 10.0, 'sl': 10.0, 'price': row['close'], 'model': m_name} for _, row in pdf[mask].iterrows()]
            scored = reporter._score_outcomes(sigs, pdf)
            wins = sum(1 for s in scored if s['result'] == 'WIN')
            wr = wins / len(sigs)
            print(f"2024 Result: T={t:.2f} Eff={eff:.3f} -> WR={wr:.1%} ({len(sigs)} trades)")

if __name__ == "__main__":
    sim_sweep_2024()
