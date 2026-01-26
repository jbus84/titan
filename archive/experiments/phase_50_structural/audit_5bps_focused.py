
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

def audit_5bps_focused():
    print("=== 5 BPS FOCUSED AUDIT (Liquid Pairs Only) ===")
    print("Pairs: EURUSD, USDJPY, EURJPY, GBPUSD")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    target_pairs = ['EURUSD', 'USDJPY', 'EURJPY', 'GBPUSD']
    
    # Audit both years to ensure robustness
    years = [2024, 2025]
    
    model_configs = [
        {'target': 'vel_5',  't': 0.52, 'tp': 5.0, 'sl': 5.0, 'regime': 'high_vel'},
        {'target': 'rev_5',  't': 0.54, 'tp': 5.0, 'sl': 5.0, 'regime': 'mean_rev'}
    ]
    
    for year in years:
        print(f"\n\n>>> AUDITING YEAR {year} <<<")
        start_dt = pd.to_datetime(f"{year}-01-01").tz_localize("UTC")
        end_dt = pd.to_datetime(f"{year+1}-01-01").tz_localize("UTC")
        
        pdf = df.filter((pl.col('timestamp') >= start_dt) & 
                        (pl.col('timestamp') < end_dt)).to_pandas()
        
        for m in model_configs:
            print(f"\n--- Model: {m['target']} (TP={m['tp']} / SL={m['sl']}) ---")
            
            # Load Explicit Models
            model_buy = joblib.load(os.path.join("models/production_cascade", f"{m['target']}_buy.joblib"))
            model_sell = joblib.load(os.path.join("models/production_cascade", f"{m['target']}_sell.joblib"))
            
            feats = model_buy.feature_name_
            
            probs_buy = model_buy.predict_proba(pdf[feats].fillna(0))
            probs_sell = model_sell.predict_proba(pdf[feats].fillna(0))
            
            pdf['prob_buy'] = probs_buy[:, 1]
            pdf['prob_sell'] = probs_sell[:, 1]
            
            # Regime Gate
            if m['regime'] == 'high_vel':
                r_mask = (pdf['avg_dur_5bps'] <= 3.3) & (pdf['avg_dur_3bps'] <= 2.5)
            else:
                r_mask = (pdf['avg_dur_5bps'] > 3.3) & (pdf['avg_dur_5bps'] <= 4.3)
                
            pip_val = pdf['pair'].apply(lambda x: 0.01 if 'JPY' in x else 0.0001)
            s_mask = (pdf['avg_spread'] / pip_val <= 1.2)
            
            base_mask = r_mask & s_mask & pdf['pair'].isin(target_pairs)
            
            buy_signals = pdf[base_mask & (pdf['prob_buy'] >= m['t'])].copy()
            sell_signals = pdf[base_mask & (pdf['prob_sell'] >= m['t'])].copy()
            
            pair_stats = []
            
            for side, signals in [('BUY', buy_signals), ('SELL', sell_signals)]:
                if len(signals) == 0: continue
                
                signals['yyyymm'] = signals['timestamp'].dt.strftime("%Y%m")
                
                for pair, pair_group in signals.groupby('pair'):
                    total_wins, total_tested = 0, 0
                    
                    for yyyymm, group in pair_group.groupby('yyyymm'):
                        tick_path = os.path.join(ftmo_cfg.TICK_ROOT, pair, f"{pair}_{yyyymm}_ticks.parquet")
                        if not os.path.exists(tick_path): continue
                        
                        ticks = pl.read_parquet(tick_path)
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
                            
                            if side == 'BUY':
                                entry_p = asks[0]
                                tp_p = entry_p * (1 + m['tp']/10000)
                                sl_p = entry_p * (1 - m['sl']/10000)
                                res = 0
                                for b in bids:
                                    if b >= tp_p: res = 1; break
                                    if b <= sl_p: res = 0; break
                            else: # SELL
                                entry_p = bids[0]
                                tp_p = entry_p * (1 - m['tp']/10000)
                                sl_p = entry_p * (1 + m['sl']/10000)
                                res = 0
                                for a in asks:
                                    if a <= tp_p: res = 1; break
                                    if a >= sl_p: res = 0; break
                                    
                            total_wins += res
                            total_tested += 1
                            
                    if total_tested > 0:
                        wr = total_wins / total_tested
                        net_bps = wr * (m['tp'] - 0.5) - (1-wr) * (m['sl'] + 0.5)
                        pair_stats.append({
                            'pair': pair,
                            'side': side,
                            'wr': wr,
                            'trades': total_tested,
                            'net_bps': net_bps
                        })
            
            if len(pair_stats) > 0:
                df_stats = pd.DataFrame(pair_stats).sort_values(['net_bps'], ascending=False)
                print(df_stats.to_markdown(index=False, floatfmt=".2f"))
            else:
                print("No trades found.")

if __name__ == "__main__":
    audit_5bps_focused()
