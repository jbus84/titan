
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

def audit_dual_signals():
    print("=== DUAL-SIGNAL PERFORMANCE AUDIT (High-Fidelity Ticks) ===")
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Audit 2024 Context
    pdf = df.filter((pl.col('timestamp') >= pd.to_datetime("2024-01-01").tz_localize("UTC")) & 
                    (pl.col('timestamp') < pd.to_datetime("2025-01-01").tz_localize("UTC"))).to_pandas()
    
    model_configs = [
        {'target': 'vel_20', 't': 0.52, 'tp': 20.0, 'sl': 20.0, 'regime': 'high_vel'},
        {'target': 'vel_10', 't': 0.52, 'tp': 10.0, 'sl': 10.0, 'regime': 'high_vel'},
        {'target': 'vel_5',  't': 0.52, 'tp': 5.0, 'sl': 5.0, 'regime': 'high_vel'},
        {'target': 'rev_5',  't': 0.54, 'tp': 5.0, 'sl': 5.0, 'regime': 'mean_rev'}
    ]
    
    profitable_pairs = ['EURUSD', 'USDJPY', 'EURJPY', 'GBPUSD', 'AUDUSD', 'NZDUSD', 'USDCHF', 'EURCHF']
    
    final_results = []
    
    for m in model_configs:
        print(f"\nEvaluating {m['target']} (@ T={m['t']})...")
        
        # Load Explicit Models
        model_buy = joblib.load(os.path.join("models/production_cascade", f"{m['target']}_buy.joblib"))
        model_sell = joblib.load(os.path.join("models/production_cascade", f"{m['target']}_sell.joblib"))
        
        # We assume they use the same features
        feats = model_buy.feature_name_
        
        # Predict Probabilities
        probs_buy = model_buy.predict_proba(pdf[feats].fillna(0))
        probs_sell = model_sell.predict_proba(pdf[feats].fillna(0))
        
        # Class 1 is ALWAYS the "Positive" (TP) class for directional models
        pdf['prob_buy'] = probs_buy[:, 1]
        pdf['prob_sell'] = probs_sell[:, 1]
        
        # Regime Gate
        if m['regime'] == 'high_vel':
            r_mask = (pdf['avg_dur_5bps'] <= 3.3) & (pdf['avg_dur_3bps'] <= 2.5)
        else:
            r_mask = (pdf['avg_dur_5bps'] > 3.3) & (pdf['avg_dur_5bps'] <= 4.3)
            
        pip_val = pdf['pair'].apply(lambda x: 0.01 if 'JPY' in x else 0.0001)
        # Using a slightly looser spread filter for SELL if needed? No, keep it consistent for now.
        s_mask = (pdf['avg_spread'] / pip_val <= 1.2)
        
        base_mask = r_mask & s_mask & pdf['pair'].isin(profitable_pairs)
        
        # BUY Signals (Explicit Buy Model says 'TP')
        buy_signals = pdf[base_mask & (pdf['prob_buy'] >= m['t'])].copy()
        # SELL Signals (Explicit Sell Model says 'TP')
        sell_signals = pdf[base_mask & (pdf['prob_sell'] >= m['t'])].copy()
        
        print(f"  Signal Count: BUY={len(buy_signals)} | SELL={len(sell_signals)}")
        
        for side, signals in [('BUY', buy_signals), ('SELL', sell_signals)]:
            if len(signals) == 0: continue
            
            signals['yyyymm'] = signals['timestamp'].dt.strftime("%Y%m")
            total_wins, total_tested = 0, 0
            
            for (pair, yyyymm), group in signals.groupby(['pair', 'yyyymm']):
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
                final_results.append({
                    'model': m['target'],
                    'side': side,
                    'wr': wr,
                    'trades': total_tested,
                    'net_bps': net_bps
                })
                print(f"  {side}: WR={wr:.1%} ({total_tested} trades) | Net BPS: {net_bps:.2f}")

    res_df = pd.DataFrame(final_results)
    print("\nFINAL HYBRID PERFORMANCE AUDIT:")
    print(res_df.to_markdown())

if __name__ == "__main__":
    audit_dual_signals()
