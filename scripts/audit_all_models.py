
import polars as pl
import pandas as pd
import numpy as np
import os
import sys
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

def audit_all_models():
    print("=== MULTI-MODEL PERFORMANCE AUDIT (Realistic Ticks) ===")
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Audit 2024 Context (Robust Sample)
    pdf = df.filter((pl.col('timestamp') >= pd.to_datetime("2024-01-01").tz_localize("UTC")) & 
                    (pl.col('timestamp') < pd.to_datetime("2025-01-01").tz_localize("UTC"))).to_pandas()
    
    # Models to analyze
    # vel_10: T=0.60, TP=10, SL=10
    # vel_5: T=0.60, TP=5, SL=5
    # rev_5: T=0.62, TP=5, SL=5
    
    model_configs = [
        {'name': 'vel_10', 't': 0.60, 'tp': 10.0, 'sl': 10.0, 'regime': 'high_vel'},
        {'name': 'vel_5', 't': 0.60, 'tp': 5.0, 'sl': 5.0, 'regime': 'high_vel'},
        {'name': 'rev_5', 't': 0.62, 'tp': 5.0, 'sl': 5.0, 'regime': 'mean_rev'}
    ]
    
    profitable_pairs = ['EURUSD', 'USDJPY', 'EURJPY', 'GBPUSD', 'AUDUSD', 'NZDUSD', 'USDCHF', 'EURCHF']
    
    model_results = []
    
    for m in model_configs:
        print(f"\nAuditing {m['name']} (@ T={m['t']})...")
        model = joblib.load(os.path.join("models/production_cascade", f"{m['name']}.joblib"))
        feats = model.feature_name_
        
        # 1. Generate Signals
        # We run on the full pdf but filter later
        pdf['prob'] = model.predict_proba(pdf[feats].fillna(0))[:, 1]
        
        # Regime Gate
        if m['regime'] == 'high_vel':
            r_mask = (pdf['avg_dur_5bps'] <= 3.3) & (pdf['avg_dur_3bps'] <= 2.5)
        else: # mean_rev
            r_mask = (pdf['avg_dur_5bps'] > 3.3) & (pdf['avg_dur_5bps'] <= 4.3)
            
        # Spread Gate (Conservative 1.2 pips)
        pip_val = pdf['pair'].apply(lambda x: 0.01 if 'JPY' in x else 0.0001)
        s_mask = (pdf['avg_spread'] / pip_val <= 1.2)
        
        # Final Signal Mask
        mask = r_mask & s_mask & (pdf['prob'] >= m['t']) & (pdf['pair'].isin(profitable_pairs))
        signals = pdf[mask].copy()
        
        if len(signals) == 0:
             print(f"No signals found for {m['name']}")
             continue
             
        # 2. Verify with Ticks
        signals['yyyymm'] = signals['timestamp'].dt.strftime("%Y%m")
        groups = signals.groupby(['pair', 'yyyymm'])
        
        total_wins = 0
        total_tested = 0
        
        for (pair, yyyymm), group in groups:
            tick_path = os.path.join(ftmo_cfg.TICK_ROOT, pair, f"{pair}_{yyyymm}_ticks.parquet")
            if not os.path.exists(tick_path): continue
            ticks = pl.read_parquet(tick_path).sort('ts' if 'ts' in pl.read_parquet(tick_path).columns else 'timestamp')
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
                tp_p = entry_p * (1 + m['tp']/10000)
                sl_p = entry_p * (1 - m['sl']/10000)
                
                res = 0 # Loss
                for b in bids:
                    if b >= tp_p: res = 1; break
                    if b <= sl_p: res = 0; break
                
                total_tested += 1
                total_wins += res
                
        if total_tested > 0:
            wr = total_wins / total_tested
            # Net BPS = WR * (TP - Comm) - (1-WR) * (SL + Comm)
            comm = 0.5
            net_bps = wr * (m['tp'] - comm) - (1-wr) * (m['sl'] + comm)
            
            model_results.append({
                'model': m['name'],
                'wr': wr,
                'trades': total_tested,
                'net_bps': net_bps,
                'tp': m['tp'],
                'sl': m['sl']
            })
            print(f"Result: {wr:.1%} ({total_tested} trades) | Net BPS: {net_bps:.2f}")

    # Output Rankings
    res_df = pd.DataFrame(model_results)
    print("\nEXPECTED RETURN PER TRADE (Realistic Ticks):")
    print(res_df.to_markdown())

if __name__ == "__main__":
    audit_all_models()
