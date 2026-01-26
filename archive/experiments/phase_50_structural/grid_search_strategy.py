
import os
import sys
import joblib
import pandas as pd
import json
import numpy as np
import polars as pl
from datetime import datetime, timedelta, timezone
from typing import List, Dict

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.forge.train import TitanTrainer
from src.forge.mrm import MRMReporter
from src.strategy.news_filter import NewsFilter
from src.strategy.ftmo_sim import precompute_trade_outcomes
import src.core.titan_config as cfg

def run_grid_search():
    print("=== STARTING MULTI-DIMENSIONAL STRATEGY GRID SEARCH ===")
    
    basis_targets = [10, 20, 25, 50]
    tp_multipliers = [0.5, 0.75, 1.0]
    entry_thresholds = [0.3, 0.4, 0.5]
    dual_filter_caps = [0.15, 0.25, 0.35]
    
    trainer = TitanTrainer()
    
    # 1. Ensure all basis models are trained
    model_map = {}
    for target in basis_targets:
        suffix = f"_{target}"
        print(f"\nChecking Model for Target {target} bps...")
        # Check if we already have a recent candidate for this suffix
        meta_files = [f for f in os.listdir("models/candidates") if f.endswith("_meta.json")]
        found = False
        for f in meta_files:
            with open(os.path.join("models/candidates", f), 'r') as mfile:
                meta = json.load(mfile)
                if meta.get('target_suffix') == suffix:
                    model_map[target] = meta
                    print(f"  Found existing: {f}")
                    found = True
                    break
        
        if not found:
            print(f"  Training new {target} bps model...")
            meta = trainer.train_candidate(dataset_end_date="2025-01-01", target_suffix=suffix)
            model_map[target] = meta

    # 2. Load Evaluation Data (2025 OOS)
    print("\nLoading OOS Validation Data (2025)...")
    full_df = trainer.load_data()
    news_filter = NewsFilter()
    full_df = news_filter.apply_filter(full_df)
    full_df = full_df.filter(pl.col('news_restricted') == False)
    
    # Exclude toxic pairs
    full_df = full_df.filter(~pl.col('pair').is_in(cfg.EXCLUDED_PAIRS))
    
    val_df_pl = full_df.filter(pl.col('timestamp') >= datetime(2025, 1, 1, tzinfo=timezone.utc))
    val_df = val_df_pl.to_pandas()
    print(f"Evaluation Scale: {len(val_df):,} bars")

    results = []
    
    # 3. Iterate through Grid
    for target in basis_targets:
        meta = model_map[target]
        print(f"\n--- EVALUATING BASIS: {target} BPS ---")
        
        # Load Models and Scaler
        cand_buy = joblib.load(meta['buy_path'])
        cand_sell = joblib.load(meta['sell_path'])
        scaler = joblib.load(os.path.join(os.path.dirname(meta['buy_path']), "scaler.joblib"))
        
        # Prepare Features
        X_val = val_df[meta['features']].fillna(0)
        X_val_scaled = scaler.transform(X_val)
        
        # Get Probabilities
        b_probs = cand_buy.predict_proba(X_val_scaled)[:, 1]
        s_probs = cand_sell.predict_proba(X_val_scaled)[:, 1]
        
        # Pre-compute Outcomes for this Basis (expensive part)
        # Note: Precompute expects TP/SL which we vary, so we precompute with SL=BasisTarget
        # But TP also varies. To keep it fast, we precompute labels for THIS side.
        # Actually, let's use the reporter's internal precompute logic but loop parameters.
        
        for tp_mult in tp_multipliers:
            tp_val = target * tp_mult
            sl_val = target
            
            print(f"  Testing Strategy: TP={tp_val:.1f} / SL={sl_val:.1f}...")
            
            # Precompute candidates for BOTH sides at this TP/SL
            buy_cands = []
            sell_cands = []
            for i, row in val_df.iterrows():
                buy_cands.append({
                    'idx': i, 'time': row['timestamp'], 'pair': row['pair'].lower(),
                    'type': 'BUY', 'price': row['close'], 'tp': tp_val, 'sl': sl_val, 'prob': b_probs[i], 'other_prob': s_probs[i],
                    'yyyymm': row['timestamp'].strftime('%Y%m')
                })
                sell_cands.append({
                    'idx': i, 'time': row['timestamp'], 'pair': row['pair'].lower(),
                    'type': 'SELL', 'price': row['close'], 'tp': tp_val, 'sl': sl_val, 'prob': s_probs[i], 'other_prob': b_probs[i],
                    'yyyymm': row['timestamp'].strftime('%Y%m')
                })
            
            # DEFINITIVE Simulation
            buy_exec = precompute_trade_outcomes(buy_cands)
            sell_exec = precompute_trade_outcomes(sell_cands)
            
            # Execute only those with 'sim_exit_time'
            buy_valid = [c for c in buy_exec if 'sim_exit_time' in c]
            sell_valid = [c for c in sell_exec if 'sim_exit_time' in c]
            
            for threshold in entry_thresholds:
                for filter_cap in dual_filter_caps:
                    
                    # Apply Logic Filter
                    b_signals = [c for c in buy_valid if c['prob'] >= threshold and c['other_prob'] < filter_cap]
                    s_signals = [c for c in sell_valid if c['prob'] >= threshold and c['other_prob'] < filter_cap]
                    
                    # One trade per pair concurrency
                    def apply_concurrency(signals):
                        signals.sort(key=lambda x: x['time'])
                        final = []
                        pair_avail = {}
                        for c in signals:
                            p, entry = c['pair'], c['time'].replace(tzinfo=None)
                            if p not in pair_avail or entry >= pair_avail[p]:
                                final.append(c)
                                pair_avail[p] = c['sim_exit_time'].replace(tzinfo=None)
                        return final

                    b_final = apply_concurrency(b_signals)
                    s_final = apply_concurrency(s_signals)
                    
                    all_final = b_final + s_final
                    
                    if not all_final:
                        continue
                        
                    # Calculate Metrics (Manual Friction)
                    comm = cfg.COMMISSION_BPS
                    slip = 0.2 # Standard slippage assumption
                    
                    tot = len(all_final)
                    def calc_net(c):
                        res = c.get('result')
                        if res == 'WIN':
                           return c['tp'] - comm
                        elif res == 'LOSS':
                           return -c['sl'] - c['entry_spread_bps'] - comm - slip
                        else:
                           # TIMEOUT - Exit at Market (Mid/Bid/Ask depending on side)
                           # Simulator already calculates gross_pnl_bps for timeout
                           return c['gross_pnl_bps'] - comm - slip

                    net_bps = sum([calc_net(c) for c in all_final])
                    wins = len([c for c in all_final if c['result'] == 'WIN'])
                    wr = wins / tot
                    avg_net = net_bps / tot
                    
                    results.append({
                        'basis': target,
                        'tp_mult': tp_mult,
                        'tp_val': tp_val,
                        'sl_val': sl_val,
                        'threshold': threshold,
                        'filter': filter_cap,
                        'trades': tot,
                        'win_rate': wr,
                        'net_bps': net_bps,
                        'avg_net': avg_net
                    })
                    
    # 4. Save and Report
    res_df = pd.DataFrame(results)
    res_df = res_df.sort_values('net_bps', ascending=False)
    
    output_path = "models/reports/grid_search_strategy.csv"
    res_df.to_csv(output_path, index=False)
    
    print(f"\nGrid Search Complete! Results saved to {output_path}")
    print("\nTOP 10 PERFOMING CONFIGS:")
    print(res_df.head(10).to_string(index=False))

if __name__ == "__main__":
    run_grid_search()
