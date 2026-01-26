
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

def limit_order_tick_audit(year, limit_offset_bps=-1.0):
    print(f"=== PASSIVE LIMIT AUDIT: {year} (Offset: {limit_offset_bps} BPS) ===")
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
    print(f"Total Signals: {len(signals)}")
    
    # 2. Verify with Ticks
    signals['yyyymm'] = signals['timestamp'].dt.strftime("%Y%m")
    groups = signals.groupby(['pair', 'yyyymm'])
    
    total_wins = 0
    total_entries = 0
    
    for (pair, yyyymm), group in groups:
        tick_path = os.path.join(ftmo_cfg.TICK_ROOT, pair, f"{pair}_{yyyymm}_ticks.parquet")
        if not os.path.exists(tick_path): continue
            
        ticks = pl.read_parquet(tick_path)
        if 'ts' in ticks.columns: ticks = ticks.rename({'ts': 'timestamp'})
        ticks = ticks.sort('timestamp')
        
        bid_arr = ticks['bid'].to_numpy()
        ask_arr = ticks['ask'].to_numpy()
        ts_arr = ticks['timestamp'].to_numpy()
        
        for _, sig in group.iterrows():
            entry_time = sig['timestamp']
            expiry_time = entry_time + timedelta(hours=12)
            
            # PASSIVE LIMIT PRICE (Buy below current price)
            limit_price = sig['close'] * (1 + limit_offset_bps/10000)
            
            start_val = np.datetime64(entry_time.replace(tzinfo=None))
            end_val = np.datetime64(expiry_time.replace(tzinfo=None))
            
            start_idx = np.searchsorted(ts_arr, start_val)
            end_idx = np.searchsorted(ts_arr, end_val)
            
            if start_idx >= len(ts_arr) or start_idx == end_idx: continue
                
            bids = bid_arr[start_idx:end_idx]
            asks = ask_arr[start_idx:end_idx]
            
            # 1. Wait for Fill (BUY limit fills at ASK or BID? Usually ASK hits your level)
            # Standard Limit logic: You fill when ASK <= Limit
            fill_hits = np.where(asks <= limit_price)[0]
            if len(fill_hits) == 0:
                continue # Never filled
                
            fill_idx = fill_hits[0]
            total_entries += 1
            
            # 2. Path from Fill
            f_bids = bids[fill_idx:]
            
            tp_price = limit_price * (1 + 10.0/10000)
            sl_price = limit_price * (1 - 10.0/10000)
            
            tp_hits = np.where(f_bids >= tp_price)[0]
            sl_hits = np.where(f_bids <= sl_price)[0]
            
            if len(tp_hits) > 0 and (len(sl_hits) == 0 or tp_hits[0] < sl_hits[0]):
                total_wins += 1
                
    if total_entries > 0:
        print(f"\nPASSIVE LIMIT RESULT {year}: {total_wins/total_entries:.1%} ({total_entries} filled)")
    else:
        print("No entries.")

if __name__ == "__main__":
    limit_order_tick_audit(2024, -2.0) # -2.0 BPS Passive
