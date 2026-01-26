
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

def sensitivity_study():
    print("=== SENSITIVITY STUDY: RECOVERING 70% IN 2025 ===")
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Analyze 2025 ONLY
    pdf = df.filter(pl.col('timestamp') >= pd.to_datetime("2025-01-01").tz_localize("UTC")).to_pandas()
    
    model_dir = "models/production_cascade"
    models_to_test = ["vel_10", "vel_5"] # Focus on momentum recovery
    
    efficiencies = [0.0, 0.001, 0.002, 0.003, 0.004, 0.005]
    thresholds = [0.52, 0.55, 0.60]
    
    results = []
    
    for m_name in models_to_test:
        fpath = os.path.join(model_dir, f"{m_name}.joblib")
        if not os.path.exists(fpath): continue
        model = joblib.load(fpath)
        m_cfg = next((m for m in cfg.MODELS if m['name'] == m_name), None)
        
        # Base Regime Mask (Fast Speed)
        regime = m_cfg['regime']
        base_mask = (pdf['avg_dur_5bps'] <= regime.get('dur_5bps_max', 3.3)) & \
                    (pdf['avg_dur_3bps'] <= regime.get('dur_3bps_max', 2.5))
        
        # Spread Filter
        pip_val = pdf['pair'].apply(lambda x: 0.01 if 'JPY' in x else 0.0001)
        spread_pips = pdf['avg_spread'] / pip_val
        base_mask &= (spread_pips <= m_cfg.get('max_spread_pips', 0.6 if m_name == 'vel_5' else 1.2))
        
        # Features & Probs
        feats = model.feature_name_
        X = pdf[feats].fillna(0)
        probs = model.predict_proba(X)[:, 1]
        
        # Label (Truth)
        label_col = f"buy_label_{int(m_cfg['tp_bps'])}"
        if label_col not in pdf.columns: label_col = 'buy_label_10' if m_cfg['tp_bps'] == 10 else 'buy_label_5'
        
        print(f"\nAnalyzing {m_name}...")
        for t in thresholds:
            for eff in efficiencies:
                # Apply Persistence Gate
                final_mask = base_mask & (probs >= t) & (pdf['efficiency_ratio_30m'] >= eff)
                
                y_true = pdf.loc[final_mask, label_col]
                if len(y_true) < 10: continue
                
                wr = (y_true == 1).mean()
                results.append({
                    'model': m_name,
                    'threshold': t,
                    'min_eff': eff,
                    'win_rate': wr,
                    'trades': len(y_true)
                })
                
    # Display Results
    res_df = pd.DataFrame(results)
    print("\nOptimization Matrix:")
    print(res_df.sort_values(['model', 'win_rate'], ascending=[True, False]).to_markdown())
    
    # Save for reference
    res_df.to_csv("models/optimization_2025_sensitivity.csv", index=False)

if __name__ == "__main__":
    sensitivity_study()
