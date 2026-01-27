
import polars as pl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta
import os
import sys

# Ensure root
sys.path.append(os.getcwd())
try:
    from src.strategy.ftmo_sim import precompute_trade_outcomes
    from src.strategy.irs_generator import IRSGenerator
    from src.forge.train import TitanTrainer
except ImportError:
    print("Run from root")
    sys.exit(1)

def get_candidates(pdf, sigs, z, pair):
    s = sigs[f"{pair}_SIGNAL"]
    pos = 0
    candidates = []
    
    for t, signal in s.items():
        current_z = z.loc[t]
        if pos == 0:
            if signal == -1: # Sell
                candidates.append({'pair': pair, 'time': t, 'price': pdf.loc[t, pair], 'type': 'SELL', 'tp': 5000, 'sl': 5000, 'timeout_hours': 0, 'yyyymm': t.strftime('%Y%m')})
                pos = -1
            elif signal == 1: # Buy
                candidates.append({'pair': pair, 'time': t, 'price': pdf.loc[t, pair], 'type': 'BUY', 'tp': 5000, 'sl': 5000, 'timeout_hours': 0, 'yyyymm': t.strftime('%Y%m')})
                pos = 1
        elif pos == -1 and current_z <= 0:
            last = candidates[-1]
            last['timeout_hours'] = max((t - last['time']).total_seconds() / 3600.0, 0.25)
            pos = 0
        elif pos == 1 and current_z >= 0:
            last = candidates[-1]
            last['timeout_hours'] = max((t - last['time']).total_seconds() / 3600.0, 0.25)
            pos = 0
    if pos != 0: candidates[-1]['timeout_hours'] = 24.0
    return candidates

def run_decay_analysis():
    print("=== IRS Entry Latency Multi-Pair Decay Audit ===")
    trainer = TitanTrainer()
    df_raw = trainer.load_data()
    
    # Expanded pairs for broader audit
    pairs = ['EURGBP', 'GBPUSD', 'AUDUSD']
    lags = [0, 5, 15, 30, 60, 120, 240] # Minutes
    timeframes = {'15m': 0.25, '60m': 1.0, '240m': 4.0}
    
    # (pair, tf, lag) -> Mean BPS
    results_map = {} 
    
    for pair in pairs:
        print(f"\n=== AUDITING PAIR: {pair} ===")
        for tf_label, tf_hours in timeframes.items():
            print(f"Processing Timeframe: {tf_label}")
            df_piv = df_raw.select(["timestamp", "pair", "close"])
            df_tf = df_piv.group_by_dynamic("timestamp", every=tf_label, group_by="pair").agg(pl.col("close").last())
            pdf = df_tf.pivot(index="timestamp", on="pair", values="close").to_pandas().set_index("timestamp").sort_index().ffill()
            
            if pair not in pdf.columns: 
                print(f"    {pair} not in data for {tf_label}")
                continue
            pdf = pdf.dropna(subset=[pair])
            
            # Generator with 120-bar window
            z_window_days = (120 * tf_hours) / 24.0
            gen = IRSGenerator(z_window_days=z_window_days, timeframe_hours=tf_hours)
            sigs = gen.generate_signals(pdf)
            z_scores = sigs[[c for c in sigs.columns if '_Z' in c]].rename(columns=lambda x: x.replace('_Z', ''))
            
            if pair not in sigs.columns.map(lambda x: x.replace('_SIGNAL', '')):
                print(f"    Signal not found for {pair}")
                continue
                
            base_candidates = get_candidates(pdf, sigs, z_scores[pair], pair)
            base_candidates = [c for c in base_candidates if c['time'].year >= 2022]
            print(f"    Trades found: {len(base_candidates)}")
            
            if not base_candidates: continue
            
            for lag in lags:
                lagged = [c.copy() for c in base_candidates]
                for c in lagged:
                    c['time'] = c['time'] + timedelta(minutes=lag)
                    c['yyyymm'] = c['time'].strftime('%Y%m')
                
                outcomes = precompute_trade_outcomes(lagged)
                if outcomes:
                    pnl = [(o['gross_pnl_bps'] - 0.5) for o in outcomes]
                    mean_pnl = np.mean(pnl)
                    results_map[(pair, tf_label, lag)] = mean_pnl
                    print(f"      Lag {lag:3}m: {mean_pnl:5.1f} BPS")

    # PLOTTING - Multi-Panel
    fig, axes = plt.subplots(1, len(pairs), figsize=(6 * len(pairs), 6), sharey=True)
    if len(pairs) == 1: axes = [axes]
    
    for i, pair in enumerate(pairs):
        ax = axes[i]
        for tf_label in timeframes.keys():
            y = [results_map.get((pair, tf_label, l), 0) for l in lags]
            ax.plot(lags, y, marker='o', label=f"{tf_label}")
        
        ax.set_title(f"Decay Curve: {pair}")
        ax.set_xlabel("Entry Lag (Minutes)")
        if i == 0: ax.set_ylabel("Mean Net BPS")
        ax.axhline(0, color='black', linestyle='--', alpha=0.3)
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    plt.tight_layout()
    os.makedirs("docs/assets/irs", exist_ok=True)
    plt.savefig("docs/assets/irs/multi_pair_latency_audit.png")
    print("\nSaved plot to docs/assets/irs/multi_pair_latency_audit.png")

if __name__ == "__main__":
    run_decay_analysis()
