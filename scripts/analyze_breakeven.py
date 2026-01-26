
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

def analyze_breakeven_spreads():
    print("=== BREAK-EVEN SPREAD ANALYSIS (Profitability Audit) ===")
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Analyze 2024 + 2025 to get robust WRs
    pdf = df.filter(pl.col('timestamp') >= pd.to_datetime("2024-01-01").tz_localize("UTC")).to_pandas()
    
    m_name = "vel_10"
    m_cfg = next((m for m in titan_cfg.MODELS if m['name'] == m_name), None)
    model = joblib.load(os.path.join("models/production_cascade", m_cfg['file']))
    
    feats = model.feature_name_
    pdf['prob'] = model.predict_proba(pdf[feats].fillna(0))[:, 1]
    
    # Filter for signals we actually take (T=0.52 + Regime)
    mask = (pdf['prob'] >= 0.52) & \
           (pdf['avg_dur_5bps'] <= 3.3) & \
           (pdf['avg_dur_3bps'] <= 2.5)
    
    # Calculate WR per pair (Theoretical Mid-Price)
    # We use 'buy_label_10' as the proxy for 10-BPS Mid-Price outcome
    pair_wr = pdf[mask].groupby('pair').agg({
        'buy_label_10': lambda x: (x == 1).sum() / len(x),
        'timestamp': 'count'
    }).rename(columns={'timestamp': 'signals', 'buy_label_10': 'theoretical_wr'})
    
    pair_wr = pair_wr[pair_wr['signals'] >= 10].copy()
    
    # Breakeven Math:
    # E[X] = WR * (TP - Cost) - (1-WR) * (SL + Cost)
    # 0 = WR * TP - WR * Cost - (1-WR) * SL - (1-WR) * Cost
    # 0 = WR * TP - SL + WR * SL - Cost
    # Cost = WR * (TP + SL) - SL
    
    tp, sl = 10.0, 10.0 # BPS
    commission = 0.5    # BPS
    
    pair_wr['total_cost_limit_bps'] = pair_wr['theoretical_wr'] * (tp + sl) - sl
    pair_wr['max_spread_pips'] = pair_wr.apply(
        lambda x: (x['total_cost_limit_bps'] - commission) * (0.01 if 'JPY' in x.name else 0.0001) / (0.01 if 'JPY' in x.name else 0.0001), 
        axis=1
    )
    # More simply: pips = bps - commission (since 1 pip = 1 bps on most pairs except JPY where 1 pip = 1 bps essentially in relative terms)
    # Let's just use BPS as the units for "Spread Tolerance"
    pair_wr['spread_tolerance_bps'] = pair_wr['total_cost_limit_bps'] - commission
    
    # Affordability at 1.0 Spread
    pair_wr['net_bps_at_1_spread'] = pair_wr['theoretical_wr'] * (tp - 1.5) - (1 - pair_wr['theoretical_wr']) * (sl + 1.5)
    
    print("\nPair Profitability & Spread Limits:")
    print(pair_wr.sort_values('theoretical_wr', ascending=False).to_markdown())
    
    # Save results
    pair_wr.to_csv("models/pair_profitability_audit.csv")

if __name__ == "__main__":
    analyze_breakeven_spreads()
