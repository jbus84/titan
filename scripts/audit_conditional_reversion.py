import os
import sys
import numpy as np
import pandas as pd
import polars as pl
import matplotlib.pyplot as plt

# Add project root
sys.path.append(os.getcwd())

from src.forge.train import TitanTrainer
from src.strategy.irs_generator import IRSGenerator

TIMEFRAME = "1h"
FFILL_LIMIT = 4
HORIZON_BARS = 12  # 12h forward return
Z_THRESHOLD = 2.0
BUFFER = 0.1 # To avoid borderline cases for "unique" signals
START_YEAR = 2022
PAIRS = [
    "EURUSD", "GBPUSD", "USDJPY", "USDCAD", "AUDUSD", "NZDUSD", "USDCHF",
    "XAUUSD", "XAGUSD", "XBRUSD",
]

def _forward_log_return(series: pd.Series, horizon: int) -> pd.Series:
    return np.log(series).diff(horizon).shift(-horizon)

def audit_conditional_reversion():
    print("=== IRS Conditional Reversion Audit: LSQ Unique Alpha ===")

    trainer = TitanTrainer()
    df = trainer.load_data()

    if START_YEAR is not None:
        df = df.filter(pl.col("timestamp").dt.year() >= START_YEAR)

    df_pivoted = df.select(["timestamp", "pair", "close"])
    df_res = df_pivoted.group_by_dynamic("timestamp", every=TIMEFRAME, group_by="pair").agg(
        pl.col("close").last()
    )
    pdf = df_res.pivot(index="timestamp", on="pair", values="close").to_pandas()
    prices_df = pdf.set_index("timestamp").sort_index().ffill(limit=FFILL_LIMIT)

    # 1. Generate Signals
    gen_usd = IRSGenerator(timeframe_hours=1.0, index_mode="usd_legs")
    gen_lsq = IRSGenerator(timeframe_hours=1.0, index_mode="lsq", loo_scope="all")

    sig_usd = gen_usd.generate_signals(prices_df)
    sig_lsq = gen_lsq.generate_signals(prices_df)

    results = []

    for pair in PAIRS:
        if pair not in prices_df.columns: continue
        
        z_u = sig_usd[f"{pair}_Z"]
        z_l = sig_lsq[f"{pair}_Z"]
        fwd = _forward_log_return(prices_df[pair], HORIZON_BARS)

        data = pd.DataFrame({"Z_USD": z_u, "Z_LSQ": z_l, "FWD": fwd}).dropna()
        if data.empty: continue

        # Define Classes
        # Class A: Both agree
        class_both = data[(data["Z_USD"].abs() >= Z_THRESHOLD) & (data["Z_LSQ"].abs() >= Z_THRESHOLD)]
        
        # Class B: LSQ Only (Z_LSQ > T, Z_USD < T-Buffer)
        class_lsq_only = data[(data["Z_LSQ"].abs() >= Z_THRESHOLD) & (data["Z_USD"].abs() < Z_THRESHOLD - BUFFER)]
        
        # Class C: USD Only (Z_USD > T, Z_LSQ < T-Buffer)
        class_usd_only = data[(data["Z_USD"].abs() >= Z_THRESHOLD) & (data["Z_LSQ"].abs() < Z_THRESHOLD - BUFFER)]

        def get_stats(subset, name):
            if subset.empty: return {"name": name, "n": 0, "acc": 0, "msr": 0}
            # Predict reversion: -sign(Z)
            acc = (( -np.sign(subset["Z_LSQ" if "LSQ" in name else "Z_USD"]) * subset["FWD"]) > 0).mean()
            msr = ( -np.sign(subset["Z_LSQ" if "LSQ" in name else "Z_USD"]) * subset["FWD"]).mean()
            return {"name": name, "n": len(subset), "acc": acc, "msr": msr}

        p_both = get_stats(class_both, "Both")
        p_lsq = get_stats(class_lsq_only, "LSQ_Only")
        p_usd = get_stats(class_usd_only, "USD_Only")

        print(f"\n[{pair}]")
        print(f"  Both:     n={p_both['n']:<4} Acc={p_both['acc']:.2%} MSR={p_both['msr']:.6f}")
        print(f"  LSQ-Only: n={p_lsq['n']:<4} Acc={p_lsq['acc']:.2%} MSR={p_lsq['msr']:.6f}")
        print(f"  USD-Only: n={p_usd['n']:<4} Acc={p_usd['acc']:.2%} MSR={p_usd['msr']:.6f}")

        results.append({
            "pair": pair,
            "both_n": p_both['n'], "both_acc": p_both['acc'], "both_msr": p_both['msr'],
            "lsq_n": p_lsq['n'], "lsq_acc": p_lsq['acc'], "lsq_msr": p_lsq['msr'],
            "usd_n": p_usd['n'], "usd_acc": p_usd['acc'], "usd_msr": p_usd['msr']
        })

    # Aggregated Stats
    res_df = pd.DataFrame(results)
    print("\n=== AGGREGATED ===")
    print(f"Total LSQ-Only Signals: {res_df['lsq_n'].sum()}")
    print(f"Avg LSQ-Only Accuracy:  {res_df[res_df['lsq_n'] > 0]['lsq_acc'].mean():.2%}")
    print(f"Avg USD-Only Accuracy:  {res_df[res_df['usd_n'] > 0]['usd_acc'].mean():.2%}")
    print(f"Avg Consensus Accuracy: {res_df[res_df['both_n'] > 0]['both_acc'].mean():.2%}")

if __name__ == "__main__":
    audit_conditional_reversion()
