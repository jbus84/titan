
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

def debug_parity_forensic():
    print("=== FORENSIC PARITY CHECK: LABEL vs SIM ===")
    trainer = TitanTrainer()
    df = trainer.load_data()
    pdf = df.filter(pl.col('timestamp') >= pd.to_datetime("2025-01-01").tz_localize("UTC")).to_pandas()
    
    m_name = "vel_10"
    m_cfg = next((m for m in cfg.MODELS if m['name'] == m_name), None)
    model = joblib.load(os.path.join("models/production_cascade", m_cfg['file']))
    
    # Get Signals (Using Sweet Spot)
    feats = model.feature_name_
    probs = model.predict_proba(pdf[feats].fillna(0))[:, 1]
    
    # Filter
    mask = (pdf['avg_dur_5bps'] <= 3.3) & (pdf['avg_dur_3bps'] <= 2.5) & \
           (pdf['efficiency_ratio_30m'] >= 0.003) & (probs >= 0.55)
    
    pip_val = pdf['pair'].apply(lambda x: 0.01 if 'JPY' in x else 0.0001)
    mask &= (pdf['avg_spread'] / pip_val <= 1.2)
    
    target_idx = np.where(mask)[0]
    print(f"Total Matches found: {len(target_idx)}")
    
    reporter = ParallelMRMReporter()
    
    matches = 0
    sim_wins = 0
    label_wins = 0
    
    for idx in target_idx:
        row = pdf.iloc[idx]
        
        # 1. Label Outcome
        l_res = row['buy_label_10']
        
        # 2. Sim Outcome
        cand = {
            'timestamp': row['timestamp'],
            'pair': row['pair'],
            'tp': 10.0,
            'sl': 10.0,
            'price': row['close']
        }
        # Run _score_outcomes on ONE signal
        scored = reporter._score_outcomes([cand], pdf) # This might be slow if we pass the whole pdf
        if not scored: continue
        s_res_raw = scored[0]['result']
        s_res = 1 if s_res_raw == 'WIN' else (0 if s_res_raw == 'LOSS' else 2)
        
        if l_res == 1: label_wins += 1
        if s_res == 1: sim_wins += 1
        
        if l_res == s_res:
             matches += 1
        else:
             print(f"Mismatch at {row['timestamp']} {row['pair']}: Label={l_res}, Sim={s_res} (RawSim={s_res_raw})")
             # Check prices
             # ...
             
    print(f"\nFINISH: Total={len(target_idx)}")
    print(f"Label Win Rate: {label_wins/len(target_idx):.1%}")
    print(f"Sim Win Rate: {sim_wins/len(target_idx):.1%}")
    print(f"Match Rate: {matches/len(target_idx):.1%}")

if __name__ == "__main__":
    debug_parity_forensic()
