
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

def anchored_tick_audit(year):
    print(f"=== ANCHORED TICK AUDIT: {year} (Entry at OHLC Close) ===")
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
    
    signals = pdf[mask].copy()
    print(f"Total Signals to Verify: {len(signals)}")
    
    # 2. Verify with Ticks (Mid Price, Entry ANCHORED to OHLC Close)
    signals['yyyymm'] = signals['timestamp'].dt.strftime("%Y%m")
    groups = signals.groupby(['pair', 'yyyymm'])
    
    total_wins = 0
    total_verified = 0
    
    for (pair, yyyymm), group in groups:
        tick_path = os.path.join(ftmo_cfg.TICK_ROOT, pair, f"{pair}_{yyyymm}_ticks.parquet")
        if not os.path.exists(tick_path): continue
            
        ticks = pl.read_parquet(tick_path)
        if 'ts' in ticks.columns: ticks = ticks.rename({'ts': 'timestamp'})
        ticks = ticks.sort('timestamp')
        
        mid_arr = ((ticks['bid'] + ticks['ask']) / 2.0).to_numpy()
        ts_arr = ticks['timestamp'].to_numpy()
        
        for _, sig in group.iterrows():
            entry_time = sig['timestamp']
            expiry_time = entry_time + timedelta(hours=12)
            
            # ANCHOR ENTRY TO OHLC CLOSE
            entry_price = sig['close']
            tp_price = entry_price * (1 + 10.0/10000)
            sl_price = entry_price * (1 - 10.0/10000)
            
            # Simulated Execution from Entry_Time onwards
            start_val = np.datetime64(entry_time.replace(tzinfo=None))
            end_val = np.datetime64(expiry_time.replace(tzinfo=None))
            
            start_idx = np.searchsorted(ts_arr, start_val)
            end_idx = np.searchsorted(ts_arr, end_val)
            
            if start_idx >= len(ts_arr) or start_idx == end_idx: continue
                
            mids = mid_arr[start_idx:end_idx]
            
            # Paths check
            tp_hits = np.where(mids >= tp_price)[0]
            sl_hits = np.where(mids <= sl_price)[0]
            
            total_verified += 1
            if len(tp_hits) > 0 and (len(sl_hits) == 0 or tp_hits[0] < sl_hits[0]):
                total_wins += 1
                
    if total_verified > 0:
        wr = total_wins / total_verified
        print(f"\nANCHORED WIN RATE {year}: {wr:.1%} ({total_verified} trades)")
    else:
        print("No signals verified.")

if __name__ == "__main__":
    anchored_tick_audit(2024)
