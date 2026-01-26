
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

def high_fidelity_audit_v2(year):
    print(f"=== HIGH-FIDELITY TICK AUDIT V2 (Corrected Alignment): {year} ===")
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
    
    # Original configuration
    mask = (pdf['avg_dur_5bps'] <= 3.3) & (pdf['avg_dur_3bps'] <= 2.5) & (probs >= 0.52)
    # Spread filter (1.2 pips)
    pip_val = pdf['pair'].apply(lambda x: 0.01 if 'JPY' in x else 0.0001)
    mask &= (pdf['avg_spread'] / pip_val <= 1.2)
    
    signals = pdf[mask].copy()
    print(f"Total Signals to Verify: {len(signals)}")
    
    # 2. Verify with Ticks
    signals['yyyymm'] = signals['timestamp'].dt.strftime("%Y%m")
    groups = signals.groupby(['pair', 'yyyymm'])
    
    total_wins = 0
    total_verified = 0
    total_matches = 0 # Matches label
    
    for (pair, yyyymm), group in groups:
        tick_path = os.path.join(ftmo_cfg.TICK_ROOT, pair, f"{pair}_{yyyymm}_ticks.parquet")
        if not os.path.exists(tick_path): continue
            
        ticks = pl.read_parquet(tick_path)
        if 'ts' in ticks.columns: ticks = ticks.rename({'ts': 'timestamp'})
        ticks = ticks.sort('timestamp')
        
        ts_arr = ticks['timestamp'].to_numpy()
        bid_arr = ticks['bid'].to_numpy()
        ask_arr = ticks['ask'].to_numpy()
        
        for _, sig in group.iterrows():
            # ENTRY TIME = Bar Start + 15 Minutes
            # Because sig['timestamp'] is the START of the 15m bar used to calculate.
            entry_time = sig['timestamp'] + timedelta(minutes=15)
            expiry_time = entry_time + timedelta(hours=4) # HORIZON MATCH: 16 bars = 4 hours
            
            # Start/End index
            entry_dt64 = np.datetime64(entry_time.replace(tzinfo=None))
            expiry_dt64 = np.datetime64(expiry_time.replace(tzinfo=None))
            
            start_idx = np.searchsorted(ts_arr, entry_dt64)
            end_idx = np.searchsorted(ts_arr, expiry_dt64)
            
            if start_idx >= len(ts_arr) or start_idx == end_idx: continue
                
            bid_slice = bid_arr[start_idx:end_idx]
            ask_slice = ask_arr[start_idx:end_idx]
            
            # Entry Price: OHLC says 'ask_close' of signal bar.
            # In tick data, this is the FIRST tick at or after entry_time.
            entry_price = ask_slice[0]
            
            tp_price = entry_price * (1 + 10.0/10000)
            sl_price = entry_price * (1 - 10.0/10000)
            
            # Outcome
            res = 'TIMEOUT'
            for b in bid_slice:
                 if b >= tp_price: res = 'WIN'; break
                 if b <= sl_price: res = 'LOSS'; break
            
            total_verified += 1
            if res == 'WIN': total_wins += 1
            
            # Compare with Label
            label = sig['buy_label_10']
            if (label == 1.0 and res == 'WIN') or (label == 0.0 and res == 'LOSS') or (label == 2.0 and res == 'TIMEOUT'):
                total_matches += 1
                
    if total_verified > 0:
        print(f"\nFINAL ALIGNED TICK RESULTS for {year}:")
        print(f"Verified: {total_verified}")
        print(f"Wins: {total_wins} ({total_wins/total_verified:.1%})")
        print(f"Label Match Rate: {total_matches/total_verified:.1%}")
    else:
        print("No signals verified.")

if __name__ == "__main__":
    high_fidelity_audit_v2(2024)
    high_fidelity_audit_v2(2025)
