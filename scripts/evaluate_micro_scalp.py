
import os
import sys
import json
import joblib
import pandas as pd
import polars as pl
import numpy as np
from datetime import datetime, timedelta, timezone

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.forge.train import TitanTrainer
from src.strategy.ftmo_sim import precompute_trade_outcomes
from src.strategy.news_filter import NewsFilter
import src.core.titan_config as cfg

def evaluate_micro_scalp():
    print("=== STARTING MICRO-SCALPING EVALUATION (5 BPS + LIMIT) ===")
    trainer = TitanTrainer()
    
    # 1. Train 5 bps Model (if not exists)
    print("\n[Step 1] Training 5 bps Basis Model...")
    candidate_meta = trainer.train_candidate(dataset_end_date="2025-01-01", target_suffix="_3")
    
    # 2. Setup Micro-Scalping Simulation (2025 OOS)
    print("\n[Step 2] Running OOS Simulation (Limit Entry, 3bps TP, 100bps SL, Time EXIT)...")
    
    # Load Data
    full_df = trainer.load_data()
    news_filter = NewsFilter()
    full_df = news_filter.apply_filter(full_df)
    full_df = full_df.filter(pl.col('news_restricted') == False)
    full_df = full_df.filter(~pl.col('pair').is_in(cfg.EXCLUDED_PAIRS))
    
    val_df_pl = full_df.filter(pl.col('timestamp') >= datetime(2025, 1, 1, tzinfo=timezone.utc))
    val_df = val_df_pl.to_pandas()
    
    # Probabilities
    cand_buy = joblib.load(candidate_meta['buy_path'])
    cand_sell = joblib.load(candidate_meta['sell_path'])
    scaler = joblib.load(os.path.join(os.path.dirname(candidate_meta['buy_path']), "scaler.joblib"))
    
    X_val = val_df[candidate_meta['features']].fillna(0)
    X_val_scaled = scaler.transform(X_val)
    
    b_probs = cand_buy.predict_proba(X_val_scaled)[:, 1]
    s_probs = cand_sell.predict_proba(X_val_scaled)[:, 1]
    
    # Params for 3 bps
    threshold = 0.50 # Higher threshold for 3 bps to weed out noise
    tp_bps = 3.0
    sl_bps = 50.0  # Slightly tighter SL for 3 bps
    entry_limit_bps = 0.0 
    timeout_hours = 1.0 # Tighter timeout (1 hour / 4 bars) for 3 bps
    
    buy_candidates = []
    sell_candidates = []
    
    for i, row in val_df.iterrows():
        if b_probs[i] >= threshold:
            buy_candidates.append({
                'idx': i, 'time': row['timestamp'], 'pair': row['pair'].lower(),
                'type': 'BUY', 'price': row['close'], 'tp': tp_bps, 'sl': sl_bps,
                'entry_limit_bps': entry_limit_bps,
                'timeout_hours': timeout_hours,
                'yyyymm': row['timestamp'].strftime('%Y%m')
            })
        if s_probs[i] >= threshold:
            sell_candidates.append({
                'idx': i, 'time': row['timestamp'], 'pair': row['pair'].lower(),
                'type': 'SELL', 'price': row['close'], 'tp': tp_bps, 'sl': sl_bps,
                'entry_limit_bps': entry_limit_bps,
                'timeout_hours': timeout_hours,
                'yyyymm': row['timestamp'].strftime('%Y%m')
            })
            
    print(f"  Simulating {len(buy_candidates)} BUY and {len(sell_candidates)} SELL signals...")
    
    executed_buy = precompute_trade_outcomes(buy_candidates)
    executed_sell = precompute_trade_outcomes(sell_candidates)
    
    # Filter for actually filled trades
    all_trades = [c for c in (executed_buy + executed_sell) if 'result' in c]
    
    # Apply concurrency (One trade per pair)
    all_trades.sort(key=lambda x: x['time'])
    final_trades = []
    pair_avail = {}
    for t in all_trades:
        p = t['pair']
        entry_ts = t['time'].replace(tzinfo=None)
        if p not in pair_avail or entry_ts >= pair_avail[p]:
            final_trades.append(t)
            pair_avail[p] = t['sim_exit_time'].replace(tzinfo=None)
            
    # Metrics
    if not final_trades:
        print("No trades executed.")
        return
        
    def calc_net(c):
        comm = cfg.COMMISSION_BPS
        slip = 0.1 # Lower slippage for micro-limit-trading?
        if c['result'] == 'WIN':
            return c['tp'] - comm
        elif c['result'] == 'LOSS':
            return -c['sl'] - c['entry_spread_bps'] - comm - slip
        else:
            return c['gross_pnl_bps'] - comm - slip

    pnls = [calc_net(t) for t in final_trades]
    wins = [t for t in final_trades if t['result'] == 'WIN']
    
    print(f"\n--- MICRO-SCALPING RESULTS ---")
    print(f"Total Trades: {len(final_trades)}")
    print(f"Win Rate:     {len(wins)/len(final_trades):.1%}")
    print(f"Net PnL BPS:  {sum(pnls):.1f}")
    print(f"Avg Net BPS:  {np.mean(pnls):.2f}")
    
if __name__ == "__main__":
    evaluate_micro_scalp()
