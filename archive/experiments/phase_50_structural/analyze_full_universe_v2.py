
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
    import src.core.titan_config as titan_cfg
    import src.core.ftmo_config as ftmo_cfg
except ImportError:
    print("Run from root")
    sys.exit(1)

def analyze_full_universe_v2():
    print("=== FULL UNIVERSE SPREAD & THEORETICAL ALPHA AUDIT ===")
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # 2024-2025 context
    pdf = df.filter(pl.col('timestamp') >= pd.to_datetime("2024-01-01").tz_localize("UTC")).to_pandas()
    
    m_name = "vel_10"
    m_cfg = next((m for m in titan_cfg.MODELS if m['name'] == m_name), None)
    model = joblib.load(os.path.join("models/production_cascade", m_cfg['file']))
    
    feats = model.feature_name_
    pdf['prob'] = model.predict_proba(pdf[feats].fillna(0))[:, 1]
    
    results = []
    for pair in ftmo_cfg.SYMBOLS.keys():
        pair_df = pdf[pdf['pair'] == pair]
        if len(pair_df) == 0: continue
            
        row = {'pair': pair}
        
        # Calculate Median Spread in Pips
        pip_val = 0.01 if 'JPY' in pair else 0.0001
        row['median_spread_pips'] = pair_df['avg_spread'].median() / pip_val
        row['90pct_spread_pips'] = pair_df['avg_spread'].quantile(0.9) / pip_val
        
        # Theoretical WR (Mid Price) at T=0.52 (Legacy Threshold)
        # We use a looser mask to see IF there is alpha
        mask_theo = (pair_df['prob'] >= 0.52) & \
                    (pair_df['avg_dur_5bps'] <= 3.3) & \
                    (pair_df['avg_dur_3bps'] <= 2.5)
        
        sigs_theo = pair_df[mask_theo]
        if len(sigs_theo) > 0:
            row['theo_wr_mid'] = (sigs_theo['buy_label_10'] == 1).mean()
            row['theo_signals'] = len(sigs_theo)
        else:
            row['theo_wr_mid'] = 0
            row['theo_signals'] = 0
            
        results.append(row)
        
    res_df = pd.DataFrame(results)
    print("\nFull Universe Market Context & Theoretical Alpha:")
    print(res_df.sort_values('theo_signals', ascending=False).to_markdown())

if __name__ == "__main__":
    analyze_full_universe_v2()
