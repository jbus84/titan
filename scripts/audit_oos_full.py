
import polars as pl
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta, timezone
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

def audit_oos_full():
    print("=== TITAN OOS FULL AUDIT (2024 & 2025) ===")
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Define Audit Periods
    periods = {
        '2024': (datetime(2024, 1, 1, tzinfo=timezone.utc), datetime(2025, 1, 1, tzinfo=timezone.utc)),
        '2025': (datetime(2025, 1, 1, tzinfo=timezone.utc), datetime(2026, 1, 1, tzinfo=timezone.utc))
    }
    
    # ADD STATIONARY FEATURES (On The Fly)
    print("Engineering Stationary Features (Rolling 20-Day)...")
    df = df.with_columns([
        (pl.col("avg_dur_5bps").rolling_mean(window_size=1920)).alias("_avg_dur_baseline"),
        (pl.col("vol_1h").rolling_mean(window_size=1920)).alias("_vol_1h_baseline")
    ])
    df = df.with_columns([
        (pl.col("avg_dur_5bps") / (pl.col("_avg_dur_baseline") + 0.01)).alias("avg_dur_5bps_rel"),
        (pl.col("vol_1h") / (pl.col("_vol_1h_baseline") + 0.01)).alias("vol_1h_rel")
    ])
    
    # Define Models to Audit (EURUSD Only)
    model_configs = [
        {'target': 'eurusd_20', 't': 0.52, 'tp': 20.0, 'sl': 20.0, 'regime': 'global'},
    ]
    
    # FILTER FOR EURUSD ONLY
    profitable_pairs = ['EURUSD']
    
    print(f"Loading Models...")
    models = {}
    for m in model_configs:
        name = m['target']
        models[name] = {}
        models[name]['buy'] = joblib.load(f"models/eurusd_pivot/{name}_buy.joblib")
        models[name]['sell'] = joblib.load(f"models/eurusd_pivot/{name}_sell.joblib")

    # Pre-calculate features/probs for efficinecy? No, do per year to save memory if needed, but loading all is fine.
    
    for year, (start_dt, end_dt) in periods.items():
        print(f"\n>>> AUDITING YEAR {year} (OOS) <<<")
        
        # Filter Data
        pdf = df.filter((pl.col('timestamp') >= start_dt) & 
                        (pl.col('timestamp') < end_dt)).to_pandas()
        
        if len(pdf) == 0:
            print(f"No data for {year}")
            continue
            
        print(f"  Data Rows: {len(pdf):,}")
        
        # Calculate Probabilities
        # We need to do this for each model because they might use slightly different features?
        # Let's check feature names from the first model.
        first_model = models['eurusd_20']['buy']
        feats = first_model.feature_name_
        X = pdf[feats].fillna(0)
        
        # Store probs
        probs = {}
        for m in model_configs:
            name = m['target']
            probs[f"{name}_buy"] = models[name]['buy'].predict_proba(X)[:, 1]
            probs[f"{name}_sell"] = models[name]['sell'].predict_proba(X)[:, 1]
            
        # Simulation Loop
        results = []
        
        for m in model_configs:
            name = m['target']
            
            # Regime Gate
            # Regime Gate
            if m['regime'] == 'high_vel':
                r_mask = (pdf['avg_dur_5bps'] <= 3.3) & (pdf['avg_dur_3bps'] <= 2.5)
            elif m['regime'] == 'mean_rev':
                r_mask = (pdf['avg_dur_5bps'] > 3.3) & (pdf['avg_dur_5bps'] <= 4.3)
            else: # Global = use the original logic? Or apply NO mask?
                  # We should still apply the Regime Mask during EXECUTION to see if the global model works in the regime.
                  # Or do we test it on EVERYTHING?
                  # The prompt implies we want to see if the Global Model generalizes better.
                  # Ideally, we still want to trade "High Velocity" setups, but using a model trained on everything.
                  # Let's keep the High Velocity mask for execution, but the model is global.
                  # Wait, if we trained on everything, maybe it finds opportunities outside high vel?
                  # For fairness, let's Stick to the High Vel mask for now to compare apples to apples with vel_20.
                  r_mask = (pdf['avg_dur_5bps'] <= 3.3) & (pdf['avg_dur_3bps'] <= 2.5)
            
            # Spread Gate (Low Spread only for 5bps, slightly looser for 20?)
            # Using standard 1.2 pip limit for now as per report guardrails
            pip_val = pdf['pair'].apply(lambda x: 0.01 if 'JPY' in x else 0.0001)
            s_mask = (pdf['avg_spread'] / pip_val <= 1.2)
            
            base_mask = r_mask & s_mask & pdf['pair'].isin(profitable_pairs)
            
            for side in ['BUY', 'SELL']:
                prob_arr = probs[f"{name}_{side.lower()}"]
                mask = base_mask & (prob_arr >= m['t'])
                signals = pdf[mask].copy()
                
                if len(signals) == 0:
                    continue
                
                # Tick Simulation
                wins = 0
                total = 0
                
                # Group by YearMonth for tick loading efficiency
                signals['yyyymm'] = signals['timestamp'].dt.strftime("%Y%m")
                
                for pair, pair_group in signals.groupby('pair'):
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
                                    
                            wins += res
                            total += 1
                            
                if total > 0:
                    wr = wins / total
                    net_bps = wr * (m['tp'] - 0.5) - (1-wr) * (m['sl'] + 0.5)
                    results.append({
                        'Model': name,
                        'Side': side,
                        'WR': wr,
                        'Trades': total,
                        'NetBPS': net_bps
                    })

        # Print Year Summary
        if results:
            res_df = pd.DataFrame(results)
            print(f"\nSummary for {year}:")
            print(res_df.sort_values('NetBPS', ascending=False).to_markdown(index=False, floatfmt=".2f"))
        else:
            print("No trades found for any model.")

if __name__ == "__main__":
    audit_oos_full()
