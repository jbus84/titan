
import polars as pl
import pandas as pd
import numpy as np
import os
import sys
import glob
import joblib
from datetime import timedelta

# Add project root
sys.path.append(os.getcwd())
try:
    import src.core.ftmo_config as ftmo_cfg
    import src.core.titan_config as titan_cfg
    from src.forge.train import TitanTrainer
except ImportError:
    print("Run from root")
    sys.exit(1)

def high_fidelity_audit(year):
    print(f"=== HIGH-FIDELITY TICK AUDIT: {year} ===")
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    start_date = pd.to_datetime(f"{year}-01-01").tz_localize("UTC")
    end_date = pd.to_datetime(f"{year+1}-01-01").tz_localize("UTC")
    pdf = df.filter((pl.col('timestamp') >= start_date) & (pl.col('timestamp') < end_date)).to_pandas()
    
    m_name = "vel_10"
    m_cfg = next((m for m in titan_cfg.MODELS if m['name'] == m_name), None)
    model = joblib.load(os.path.join("models/production_cascade", m_cfg['file']))
    
    # 1. Generate Signals
    feats = model.feature_name_
    probs = model.predict_proba(pdf[feats].fillna(0))[:, 1]
    
    mask = (pdf['avg_dur_5bps'] <= 3.3) & (pdf['avg_dur_3bps'] <= 2.5) & (probs >= 0.52)
    pip_val = pdf['pair'].apply(lambda x: 0.01 if 'JPY' in x else 0.0001)
    mask &= (pdf['avg_spread'] / pip_val <= 1.2)
    
    signals = pdf[mask].copy()
    print(f"Total Signals to Verify: {len(signals)}")
    
    # 2. Verify with Ticks (Vectorized per Pair/Month)
    signals['yyyymm'] = signals['timestamp'].dt.strftime("%Y%m")
    groups = signals.groupby(['pair', 'yyyymm'])
    
    total_wins = 0
    total_verified = 0
    
    for (pair, yyyymm), group in groups:
        tick_path = os.path.join(ftmo_cfg.TICK_ROOT, pair, f"{pair}_{yyyymm}_ticks.parquet")
        if not os.path.exists(tick_path):
            continue
            
        ticks = pl.read_parquet(tick_path)
        # Rename if needed
        if 'ts' in ticks.columns: ticks = ticks.rename({'ts': 'timestamp'})
        ticks = ticks.sort('timestamp')
        
        ts_arr = ticks['timestamp'].to_numpy()
        bid_arr = ticks['bid'].to_numpy()
        ask_arr = ticks['ask'].to_numpy()
        
        for _, sig in group.iterrows():
            entry_time = sig['timestamp']
            expiry_time = entry_time + timedelta(hours=12)
            
            # Start/End index
            start_val = np.datetime64(entry_time.replace(tzinfo=None))
            end_val = np.datetime64(expiry_time.replace(tzinfo=None))
            
            start_idx = np.searchsorted(ts_arr, start_val)
            end_idx = np.searchsorted(ts_arr, end_val)
            
            if start_idx >= len(ts_arr) or start_idx == end_idx:
                continue
                
            bid_slice = bid_arr[start_idx:end_idx]
            ask_slice = ask_arr[start_idx:end_idx]
            
            # Entry at first available tick
            entry_price = ask_slice[0] # BUY entry at ASK
            tp_price = entry_price * (1 + 10.0/10000)
            sl_price = entry_price * (1 - 10.0/10000)
            
            # Exit at BID
            tp_hits = np.where(bid_slice >= tp_price)[0]
            sl_hits = np.where(bid_slice <= sl_price)[0]
            
            total_verified += 1
            if len(tp_hits) > 0 and (len(sl_hits) == 0 or tp_hits[0] < sl_hits[0]):
                total_wins += 1
                
    if total_verified > 0:
        wr = total_wins / total_verified
        print(f"\nFINAL TICK RESULTS FOR {year}:")
        print(f"Verified: {total_verified}")
        print(f"Wins: {total_wins}")
        print(f"Win Rate: {wr:.1%}")
    else:
        print("No signals verified.")

if __name__ == "__main__":
    high_fidelity_audit(2024)
    high_fidelity_audit(2025)
