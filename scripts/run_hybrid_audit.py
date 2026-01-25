
import polars as pl
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta
import sys
import os

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
    import src.core.ftmo_config as ftmo_cfg
except ImportError:
    print("Run from root")
    sys.exit(1)

def run_hybrid_audit():
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Audit 2024
    pdf = df.filter((pl.col('timestamp') >= pd.to_datetime("2024-01-01").tz_localize("UTC")) & 
                    (pl.col('timestamp') < pd.to_datetime("2025-01-01").tz_localize("UTC"))).to_pandas()
    
    model = joblib.load("models/production_cascade/vel_10.joblib")
    pdf['prob'] = model.predict_proba(pdf[model.feature_name_].fillna(0))[:, 1]
    
    h_vel = (pdf['avg_dur_5bps'] <= 3.3) & (pdf['avg_dur_3bps'] <= 2.5)
    pip_val = pdf['pair'].apply(lambda x: 0.01 if 'JPY' in x else 0.0001)
    spread_mask = (pdf['avg_spread'] / pip_val <= 1.2)
    
    for t in [0.60, 0.65, 0.66, 0.67, 0.68]:
        mask = h_vel & spread_mask & (pdf['prob'] >= t) & (pdf['pair'].isin(['EURUSD', 'USDJPY', 'EURJPY', 'GBPUSD', 'AUDUSD', 'NZDUSD', 'USDCHF', 'EURCHF']))
        signals = pdf[mask].copy()
        
        if len(signals) == 0:
            print(f"T={t}: No signals")
            continue
            
        signals['yyyymm'] = signals['timestamp'].dt.strftime("%Y%m")
        total_wins, total_tested = 0, 0
        
        for (pair, yyyymm), group in signals.groupby(['pair', 'yyyymm']):
            tick_path = os.path.join(ftmo_cfg.TICK_ROOT, pair, f"{pair}_{yyyymm}_ticks.parquet")
            if not os.path.exists(tick_path): continue
            
            ticks = pl.read_parquet(tick_path)
            # Find TS column
            ts_col = 'ts' if 'ts' in ticks.columns else 'timestamp'
            
            ts_arr = ticks[ts_col].to_numpy()
            bid_arr = ticks['bid'].to_numpy()
            ask_arr = ticks['ask'].to_numpy()
            
            for _, sig in group.iterrows():
                entry_time = sig['timestamp'] + timedelta(minutes=15)
                expiry_time = entry_time + timedelta(hours=4)
                
                start_idx = np.searchsorted(ts_arr, np.datetime64(entry_time.replace(tzinfo=None)))
                end_idx = np.searchsorted(ts_arr, np.datetime64(expiry_time.replace(tzinfo=None)))
                
                if start_idx >= len(ts_arr) or start_idx == end_idx: continue
                
                bids = bid_arr[start_idx:end_idx]
                asks = ask_arr[start_idx:end_idx]
                
                entry_p = asks[0]
                tp_p, sl_p = entry_p * 1.0010, entry_p * 0.9990
                
                res = 0
                for b in bids:
                    if b >= tp_p: res = 1; break
                    if b <= sl_p: res = 0; break
                total_wins += res
                total_tested += 1
                
        if total_tested > 0:
            print(f"T={t}: WR={total_wins/total_tested:.1%} ({total_tested} trades)")
        else:
            print(f"T={t}: 0 trades tested (Tick mismatch)")

if __name__ == "__main__":
    run_hybrid_audit()
