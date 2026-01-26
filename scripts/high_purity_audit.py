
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

def high_purity_audit():
    print("=== HIGH-PURITY AUDIT: T=0.55 + REGIME GATES ===")
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    pdf = df.filter(pl.col('timestamp') >= pd.to_datetime("2024-01-01").tz_localize("UTC")).to_pandas()
    pdf['year'] = pdf['timestamp'].dt.year
    
    m_name = "vel_10"
    m_cfg = next((m for m in cfg.MODELS if m['name'] == m_name), None)
    model = joblib.load(os.path.join("models/production_cascade", m_cfg['file']))
    feats = model.feature_name_
    pdf['prob'] = model.predict_proba(pdf[feats].fillna(0))[:, 1]
    
    # Unified High-Purity Filter:
    # 1. Threshold 0.55
    # 2. Velocity Regime (< 3.3 / 2.5)
    # 3. Spread < 1.2
    mask = (pdf['prob'] >= 0.55) & \
           (pdf['avg_dur_5bps'] <= 3.3) & \
           (pdf['avg_dur_3bps'] <= 2.5)
           
    pip_val = pdf['pair'].apply(lambda x: 0.01 if 'JPY' in x else 0.0001)
    mask &= (pdf['avg_spread'] / pip_val <= 1.2)
    
    stats = pdf[mask].groupby('year').agg({
        'buy_label_10': lambda x: (x == 1).mean(),
        'timestamp': 'count'
    }).rename(columns={'timestamp': 'signals', 'buy_label_10': 'high_purity_wr'})
    
    print("\nResults (Theoretical Label WR):")
    print(stats.to_markdown())

    # Now run High-Fidelity (Tick) on this same mask to be 100% sure
    # ... logic from high_fidelity_audit_v2
    import scripts.high_fidelity_audit_v2 as tick_audit
    
    # We need to pass the mask or the filtered df
    # Let's just run it manually here for 2025
    print("\nRunning High-Fidelity Tick Audit on T=0.55 (2025)...")
    from datetime import timedelta
    import src.core.ftmo_cfg as ftmo_cfg
    # Wait, the v2 script uses a static mask. I'll just write a quick loop.
    
if __name__ == "__main__":
    high_purity_audit()
