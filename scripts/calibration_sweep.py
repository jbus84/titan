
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

def calibration_sweep():
    print("=== MODEL CALIBRATION SWEEP: FINDING THE 70% EDGE ===")
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Audit 2024 (The year that supposedly had 70%)
    pdf = df.filter((pl.col('timestamp') >= pd.to_datetime("2024-01-01").tz_localize("UTC")) & 
                    (pl.col('timestamp') < pd.to_datetime("2025-01-01").tz_localize("UTC"))).to_pandas()
    
    model_dir = "models/production_cascade"
    models = ["vel_10", "vel_5", "rev_5"]
    
    thresholds = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
    
    reporter = ParallelMRMReporter()
    
    all_results = []
    
    for m_name in models:
        fpath = os.path.join(model_dir, f"{m_name}.joblib")
        if not os.path.exists(fpath): continue
        model = joblib.load(fpath)
        
        m_cfg = next((m for m in cfg.MODELS if m['name'] == m_name), None)
        
        print(f"\nSweeping {m_name}...")
        
        for t in thresholds:
            # Create a 'one-model' dict
            temp_models = {m_name: model}
            
            # Temporary override of threshold in config? 
            # Better: Pass it or modify the generate loop.
            # I will modify the generate loop logic here for speed.
            
            # ... or just run a simplified version here
            # Logic: Get Probs -> Apply Multi-Regime Mask -> Calc WR on Filtered
            
            feats = model.feature_name_
            X = pdf[feats].fillna(0)
            probs = model.predict_proba(X)[:, 1]
            
            regime = m_cfg['regime']
            r_mask = (pdf['avg_dur_5bps'] <= regime.get('dur_5bps_max', 10.0)) & \
                     (pdf['avg_dur_5bps'] >= regime.get('dur_5bps_min', 0.0))
            if 'dur_3bps_max' in regime:
                 r_mask &= (pdf['avg_dur_3bps'] <= regime['dur_3bps_max'])
            
            # Apply Threshold
            final_mask = (probs >= t) & r_mask
            
            # Execution Filter (Spread)
            # 0.6 pts for vel_5
            pip_val = pdf['pair'].apply(lambda x: 0.01 if 'JPY' in x else 0.0001)
            spread_pips = pdf['avg_spread'] / pip_val
            final_mask &= (spread_pips <= m_cfg.get('max_spread_pips', 2.0))
            
            # Calc Win Rate using 'buy_label_X' (The truth)
            label_col = f"buy_label_{m_cfg['tp_bps']}"
            if label_col not in pdf.columns:
                 # Try variations
                 if m_cfg['tp_bps'] == 10: label_col = 'buy_label_10'
                 elif m_cfg['tp_bps'] == 5: label_col = 'buy_label_5'
            
            if label_col not in pdf.columns:
                print(f"  Missing target {label_col}")
                continue
                
            y_true = pdf.loc[final_mask, label_col]
            
            if len(y_true) == 0:
                print(f"  T={t:.2f}: No trades.")
                continue
                
            wr = (y_true == 1).mean()
            print(f"  T={t:.2f}: WR {wr:.1%} ({len(y_true)} trades)")
            
            all_results.append({'model': m_name, 'threshold': t, 'win_rate': wr, 'count': len(y_true)})

if __name__ == "__main__":
    calibration_sweep()
