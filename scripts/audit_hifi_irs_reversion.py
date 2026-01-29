import os
import sys
import numpy as np
import pandas as pd
import polars as pl
from scipy import stats
import matplotlib.pyplot as plt

# Add project root
sys.path.append(os.getcwd())

from src.forge.train import TitanTrainer
from src.strategy.irs_generator import IRSGenerator

# --- CONFIG ---
TIMEFRAME = "15m"  # FULL FAT
FFILL_LIMIT = 4
HORIZON_BARS = 48  # 12h horizon @ 15m = 48 bars
Z_THRESHOLD = 2.0
BUFFER = 0.1
START_YEAR = 2018
OOS_START = "2024-01-01"
LOAD_FROM_CACHE = False # Ensure signal regeneration with min_periods fix
PAIRS = [
    "EURUSD", "GBPUSD", "USDJPY", "USDCAD", "AUDUSD", "NZDUSD", "USDCHF",
    "XAUUSD", "XAGUSD", "XBRUSD",
]

def _forward_log_return(series: pd.Series, horizon: int) -> pd.Series:
    return np.log(series).diff(horizon).shift(-horizon)

def binomial_confidence_interval(successes, n, confidence=0.95):
    if n == 0: return (0, 0)
    # Clopper-Pearson interval
    alpha = 1 - confidence
    lower = stats.beta.ppf(alpha/2, successes, n - successes + 1) if successes > 0 else 0
    upper = stats.beta.ppf(1 - alpha/2, successes + 1, n - successes) if successes < n else 1
    return lower, upper

def run_hifi_audit():
    print(f"=== IRS Hi-Fi Audit: Statistical Hardening (TF={TIMEFRAME}) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    print(f"DEBUG: Loaded data of type {type(df)}")
    
    # Prepare Unfiltered Prices
    print("Preparing unfiltered prices for Network estimation...")
    df_pivoted = df.select(["timestamp", "pair", "close"])
    df_res = df_pivoted.group_by_dynamic("timestamp", every=TIMEFRAME, group_by="pair").agg(
        pl.col("close").last()
    )
    pdf = df_res.pivot(index="timestamp", on="pair", values="close").to_pandas()
    prices_unfiltered = pdf.set_index("timestamp").sort_index().ffill(limit=FFILL_LIMIT)
    prices_oos = prices_unfiltered[prices_unfiltered.index >= OOS_START]

    # Check for cache
    cache_lsq = "data/audit/sig_lsq_hifi.parquet"
    cache_usd = "data/audit/sig_usd_hifi.parquet"
    
    if LOAD_FROM_CACHE and os.path.exists(cache_lsq) and os.path.exists(cache_usd):
        print("Loading signals from cache...")
        sig_lsq_oos = pd.read_parquet(cache_lsq)
        sig_usd_oos = pd.read_parquet(cache_usd)
    else:
        # 1. Generate Signals
        print(f"Generating signals using index_mode='lsq' (LOO='all')...")
        gen_lsq = IRSGenerator(timeframe_hours=0.25, index_mode="lsq", loo_scope="all")
        gen_usd = IRSGenerator(timeframe_hours=0.25, index_mode="usd_legs")
        
        sig_lsq = gen_lsq.generate_signals(prices_unfiltered)
        sig_usd = gen_usd.generate_signals(prices_unfiltered)
        
        # 3. OOS Partitioning (2024-2026)
        print(f"Filtering for OOS Window: {OOS_START}+")
        sig_lsq_oos = sig_lsq[sig_lsq.index >= OOS_START]
        sig_usd_oos = sig_usd[sig_usd.index >= OOS_START]
        
        # Cache signals to avoid recalculation
        os.makedirs("data/audit", exist_ok=True)
        sig_lsq_oos.to_parquet(cache_lsq)
        sig_usd_oos.to_parquet(cache_usd)
        print("Signals cached to data/audit/")
    
    all_results = []
    
    for pair in PAIRS:
        if pair not in prices_oos.columns: continue
        
        z_l = sig_lsq_oos.get(f"{pair}_Z")
        z_u = sig_usd_oos.get(f"{pair}_Z")
        if z_l is None or z_u is None: continue
        
        price = prices_oos[pair]
        fwd_ret = _forward_log_return(price, HORIZON_BARS)
        
        data = pd.DataFrame({
            "Z_LSQ": z_l,
            "Z_USD": z_u,
            "FWD": fwd_ret,
            "PRICE": price
        }).dropna()
        
        if data.empty: continue
        
        # Define Disagreement Classes
        mask_lsq = data["Z_LSQ"].abs() >= Z_THRESHOLD
        mask_usd = data["Z_USD"].abs() >= Z_THRESHOLD
        
        cl_both = data[mask_lsq & mask_usd]
        cl_lsq_only = data[mask_lsq & ~mask_usd]
        cl_usd_only = data[~mask_lsq & mask_usd]
        
        print(f"[{pair}] Signals Found - Both: {len(cl_both)}, LSQ_Only: {len(cl_lsq_only)}, USD_Only: {len(cl_usd_only)}")
        
        def process_class(subset, name):
            if subset.empty: return None
            
            # If "Both", use LSQ as the primary for direction
            target_z = "Z_LSQ" if ("LSQ" in name or "Both" in name) else "Z_USD"
            
            # Directional Acc
            successful = ((-np.sign(subset[target_z]) * subset["FWD"]) > 0)
            hits = successful.sum()
            n = len(subset)
            acc = hits / n
            low, high = binomial_confidence_interval(hits, n)
            
            # PnL (BPS)
            bps_returns = -np.sign(subset[target_z]) * subset["FWD"] * 10000
            total_pnl = bps_returns.sum()
            avg_pnl = bps_returns.mean()
            
            # DD (Estimation on subset)
            cum_pnl = bps_returns.cumsum()
            max_cum = cum_pnl.expanding().max()
            dd = (cum_pnl - max_cum).min()
            
            return {
                "pair": pair, "SIGNAL_TYPE": name, "n": n, 
                "acc": acc, "ci_low": low, "ci_high": high,
                "total_pnl": total_pnl, "avg_pnl": avg_pnl, "max_dd": dd
            }
            
        all_results.append(process_class(cl_both, "Both"))
        all_results.append(process_class(cl_lsq_only, "LSQ_Only"))
        all_results.append(process_class(cl_usd_only, "USD_Only"))
        
    final_results = [r for r in all_results if r is not None]
    if not final_results:
        print("No signals found for audit criteria.")
        return
        
    res_df = pd.DataFrame(final_results)
    
    print("\n=== Audit Summary (OOS 2024-2026) ===")
    
    # Recalculate CI for Aggregated
    for cls in ["Both", "LSQ_Only", "USD_Only"]:
        sub = res_df[res_df["SIGNAL_TYPE"] == cls]
        if sub.empty: continue
        
        total_n = sub["n"].sum()
        weighted_acc = (sub["acc"] * sub["n"]).sum() / total_n
        hits = int(weighted_acc * total_n)
        low, high = binomial_confidence_interval(hits, total_n)
        
        print(f"\n[{cls}]")
        print(f"  Signals:   {total_n}")
        print(f"  Accuracy:  {weighted_acc:.2%}")
        print(f"  95% CI:    [{low:.2%}, {high:.2%}]")
        print(f"  Total PnL: {sub['total_pnl'].sum():.1f} BPS")
        print(f"  Avg Trade: {sub['total_pnl'].sum()/total_n:.2f} BPS")

    print("\nAudit Complete.")
    
    print("\nAudit Complete.")

if __name__ == "__main__":
    run_hifi_audit()
