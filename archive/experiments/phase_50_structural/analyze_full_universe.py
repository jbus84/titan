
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

def analyze_full_universe_density():
    print("=== FULL UNIVERSE SIGNAL DENSITY ANALYSIS ===")
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    pdf = df.filter(pl.col('timestamp') >= pd.to_datetime("2024-01-01").tz_localize("UTC")).to_pandas()
    
    m_name = "vel_10"
    m_cfg = next((m for m in titan_cfg.MODELS if m['name'] == m_name), None)
    model = joblib.load(os.path.join("models/production_cascade", m_cfg['file']))
    
    feats = model.feature_name_
    pdf['prob'] = model.predict_proba(pdf[feats].fillna(0))[:, 1]
    
    thresholds = [0.50, 0.52, 0.55, 0.60]
    
    # Check Tick Data Availability
    available_pairs = []
    missing_pairs = []
    for pair in ftmo_cfg.SYMBOLS.keys():
        path_2024 = os.path.join(ftmo_cfg.TICK_ROOT, pair, f"{pair}_202401_ticks.parquet")
        if os.path.exists(path_2024):
            available_pairs.append(pair)
        else:
            missing_pairs.append(pair)
            
    print(f"\nTick Data Available for: {len(available_pairs)} pairs")
    if missing_pairs:
        print(f"Missing Tick Data for: {missing_pairs}")

    results = []
    for pair in ftmo_cfg.SYMBOLS.keys():
        pair_df = pdf[pdf['pair'] == pair]
        if len(pair_df) == 0:
            results.append({'pair': pair, 'total_bars': 0, 'status': 'No OHLC Data'})
            continue
            
        row = {'pair': pair, 'total_bars': len(pair_df)}
        
        # Base Regime Mask
        regime_mask = (pair_df['avg_dur_5bps'] <= 3.3) & (pair_df['avg_dur_3bps'] <= 2.5)
        row['regime_pass_pct'] = regime_mask.mean() * 100
        
        # Spread Filter
        pip_val = 0.01 if 'JPY' in pair else 0.0001
        spread_mask = (pair_df['avg_spread'] / pip_val <= 1.2)
        row['spread_pass_pct'] = spread_mask.mean() * 100
        
        for t in thresholds:
            t_mask = regime_mask & spread_mask & (pair_df['prob'] >= t)
            row[f'sig_density_T{int(t*100)}'] = t_mask.sum()
            
        results.append(row)
        
    res_df = pd.DataFrame(results)
    print("\nSignal Density & Filter Passage per Pair (2024-2025):")
    print(res_df.to_markdown())

if __name__ == "__main__":
    analyze_full_universe_density()
