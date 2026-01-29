import os
import sys
import numpy as np
import pandas as pd
import polars as pl
import glob
from scipy import stats
from datetime import time

# Add project root
sys.path.append(os.getcwd())

from src.strategy.irs_generator import IRSGenerator
from src.strategy.news_filter import NewsFilter

# --- CONFIG ---
TIMEFRAME = "15m"
OOS_START = "2024-01-01"
Z_THRESHOLD = 2.0
EXIT_Z = 0.0
MAX_HOLD_BARS = 96  # 24h @ 15m
SPREAD_BPS = 1.0    # Round-turn spread tax

# Production-safe filters (do NOT delete bars; only gate entries/optional forced exits)
APPLY_NEWS_FILTER = True
NEWS_BUFFER_MINUTES = 30
FORCE_FLAT_ON_NEWS = False

APPLY_WEEKEND_FILTER = True
FRIDAY_CUTOFF_UTC = "20:00"  # HH:MM
SUNDAY_OPEN_UTC = "21:00"    # HH:MM
FORCE_FLAT_ON_WEEKEND = False

# Expanded Universe (Production G11 Trade Set)
PAIRS = [
    "EURUSD", "GBPUSD", "USDJPY", "USDCAD", "AUDUSD", "NZDUSD", "USDCHF",
    "XAUUSD", "XAGUSD", "XBRUSD"
]

def binomial_confidence_interval(successes, n, confidence=0.95):
    if n == 0: return (0, 0)
    alpha = 1 - confidence
    lower = stats.beta.ppf(alpha/2, successes, n - successes + 1) if successes > 0 else 0
    upper = stats.beta.ppf(1 - alpha/2, successes + 1, n - successes) if successes < n else 1
    return lower, upper

def load_unfiltered_prices():
    files = sorted(glob.glob("data/ml/features_ohlc_realistic/*.parquet"))
    dfs = []
    print(f"Found {len(files)} pair files in data/ml/features_ohlc_realistic/")
    for f in files:
        # Match _ohlc.parquet format
        pair = os.path.basename(f).replace("_ohlc.parquet", "")
        
        # Explicitly exclude XTIUSD as it's not supported by IRSGenerator
        if pair == "XTIUSD":
            continue
            
        # Only load OHLC pairs we recognize
        df = pl.read_parquet(f).select(["timestamp", "close"]).with_columns(pl.lit(pair).alias("pair"))
        dfs.append(df)
    
    print(f"Loaded {len(dfs)} pairs (excluded XTIUSD)")
    full_df = pl.concat(dfs).pivot(index="timestamp", on="pair", values="close")
    return full_df.sort("timestamp").to_pandas().set_index("timestamp")


def _parse_hhmm(value: str) -> tuple[int, int]:
    parts = value.split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid time format: {value}")
    return int(parts[0]), int(parts[1])


def build_weekend_mask(index: pd.DatetimeIndex) -> pd.Series:
    if index.tz is not None:
        idx = index.tz_convert("UTC")
    else:
        idx = index

    cutoff_h, cutoff_m = _parse_hhmm(FRIDAY_CUTOFF_UTC)
    open_h, open_m = _parse_hhmm(SUNDAY_OPEN_UTC)
    cutoff_min = cutoff_h * 60 + cutoff_m
    open_min = open_h * 60 + open_m

    dow = idx.dayofweek
    mins = idx.hour * 60 + idx.minute

    friday_block = (dow == 4) & (mins >= cutoff_min)
    saturday_block = (dow == 5)
    sunday_block = (dow == 6) & (mins < open_min)

    return pd.Series(friday_block | saturday_block | sunday_block, index=index)


def build_news_mask(index: pd.DatetimeIndex) -> pd.Series:
    nf = NewsFilter()
    if nf.news_df is None:
        return pd.Series(False, index=index)

    ts = index.to_list()
    df = pl.DataFrame({"timestamp": ts})
    filtered = nf.apply_filter(df, timestamp_col="timestamp", buffer_minutes=NEWS_BUFFER_MINUTES)
    return pd.Series(filtered["news_restricted"].to_list(), index=index)

def simulate_trades(price_series, signal_mask, full_z_series, pair, no_entry_mask=None, force_exit_mask=None):
    """
    Simulates trades with:
    - Entry triggered by signal_mask
    - Exit determined by full_z_series (Unmasked)
    """
    trades = []
    in_pos = False
    entry_idx = None
    direction = 0
    entry_price = 0
    
    # Align indices
    if no_entry_mask is None:
        no_entry_mask = pd.Series(False, index=price_series.index)
    if force_exit_mask is None:
        force_exit_mask = pd.Series(False, index=price_series.index)

    common = pd.concat(
        [price_series, signal_mask, full_z_series, no_entry_mask, force_exit_mask],
        axis=1
    ).dropna(subset=[price_series.name, full_z_series.name])
    if common.empty: return []
    
    prices = common.iloc[:, 0]
    mask = common.iloc[:, 1]
    zs = common.iloc[:, 2]
    no_entry = common.iloc[:, 3].fillna(False)
    force_exit = common.iloc[:, 4].fillna(False)
    
    for i in range(len(zs)):
        z = zs.iloc[i]
        p = prices.iloc[i]
        m = mask.iloc[i]
        
        if not in_pos:
            # Entry Trigger: Signal must exist in the mask
            if not pd.isna(m) and not no_entry.iloc[i]:
                in_pos = True
                entry_idx = i
                direction = -np.sign(m) # Trade against the signal Z
                entry_price = p
        else:
            # Exit Logic: Use full_z_series (Unmasked)
            exit_cond = False
            duration = i - entry_idx
            
            # 1. Forced exits (news/weekend)
            if force_exit.iloc[i]:
                exit_cond = True
            # 2. Z-cross exit (Mean Reversion)
            if direction == 1 and z >= EXIT_Z: exit_cond = True
            elif direction == -1 and z <= EXIT_Z: exit_cond = True
            
            # 3. Max duration safety
            if duration >= MAX_HOLD_BARS: exit_cond = True
            
            if exit_cond:
                exit_price = p
                raw_ret = (exit_price / entry_price - 1) * direction
                net_ret_bps = (raw_ret * 10000) - SPREAD_BPS
                
                trades.append({
                    "entry_time": zs.index[entry_idx],
                    "exit_time": zs.index[i],
                    "direction": direction,
                    "net_bps": net_ret_bps,
                    "raw_acc": 1 if raw_ret > 0 else 0,
                    "duration": duration
                })
                in_pos = False
                
    return trades

def run_hifi_v3_audit():
    print(f"=== IRS Hardened Audit V3: Production Parity (TF={TIMEFRAME}) ===")
    
    # 1. Truly Unfiltered Data
    print("Loading raw OHLC data from data/ml/features_ohlc_realistic...")
    prices_raw = load_unfiltered_prices()

    # Integrity Check: Ensure ALL G11 pairs are present
    missing_pairs = [p for p in PAIRS if p not in prices_raw.columns]
    if missing_pairs:
        print(f"CRITICAL WARNING: Missing pairs in G11 basket: {missing_pairs}")
        print("Audit cannot claim 'Full G11' status.")
    else:
        print("Confimed: Full G11 Basket present in data.")
    
    # Prune to 2023+ to accelerate LSQ solves (OOS starts 2024)
    prices_raw = prices_raw[prices_raw.index >= "2023-01-01"]
    print(f"Pruned to 2023+ for efficiency: {len(prices_raw)} bars")
    
    # 2. LSQ Solve (Unfiltered)
    gen_lsq = IRSGenerator(timeframe_hours=0.25, index_mode="lsq", loo_scope="all")
    gen_usd = IRSGenerator(timeframe_hours=0.25, index_mode="usd_legs")
    
    print("Generating LSQ and USD-leg signals...")
    sig_lsq = gen_lsq.generate_signals(prices_raw)
    sig_usd = gen_usd.generate_signals(prices_raw)
    
    # Measure True Sample Integrity: Intersection of ALL Available Z-scores
    # IRSGenerator uses all columns in prices_raw for the solve.
    # Therefore, a valid LSQ timestamp requires ALL input pairs to have data.
    # We check all "_Z" columns present in the output.
    all_z_cols = [c for c in sig_lsq.columns if c.endswith("_Z")]
    valid_sample = sig_lsq[all_z_cols].dropna(how='any')
    print(f"True Sample Integrity (All {len(all_z_cols)} Pairs): {len(valid_sample)} bars ({len(valid_sample)/len(prices_raw):.1%})")
    
    # 3. OOS Simulation (Exclusive Partitioning)
    print(f"Starting OOS Simulation: {OOS_START}+")
    prices_oos = prices_raw[prices_raw.index >= OOS_START]
    lsq_oos = sig_lsq[sig_lsq.index >= OOS_START]
    usd_oos = sig_usd[sig_usd.index >= OOS_START]

    # Production-safe filters (entry gating + optional forced exits)
    no_entry_mask = pd.Series(False, index=prices_oos.index)
    force_exit_mask = pd.Series(False, index=prices_oos.index)

    if APPLY_NEWS_FILTER:
        news_mask = build_news_mask(prices_oos.index)
        no_entry_mask |= news_mask
        if FORCE_FLAT_ON_NEWS:
            force_exit_mask |= news_mask
        print(f"News filter: blocked {news_mask.mean():.2%} of bars (buffer={NEWS_BUFFER_MINUTES}m)")

    if APPLY_WEEKEND_FILTER:
        weekend_mask = build_weekend_mask(prices_oos.index)
        no_entry_mask |= weekend_mask
        if FORCE_FLAT_ON_WEEKEND:
            force_exit_mask |= weekend_mask
        print(f"Weekend filter: blocked {weekend_mask.mean():.2%} of bars (Fri {FRIDAY_CUTOFF_UTC} → Sun {SUNDAY_OPEN_UTC} UTC)")

    if (APPLY_NEWS_FILTER or APPLY_WEEKEND_FILTER) and (FORCE_FLAT_ON_NEWS or FORCE_FLAT_ON_WEEKEND):
        print(f"Forced exits: {force_exit_mask.mean():.2%} of bars")
    
    results = []
    
    # 4. Reporting (Global Aggregation)
    all_trades = pd.DataFrame(results) # Contains 'class', 'raw_acc', 'net_bps', 'duration' for ALL individual trades
    
    # Unpack the list of dicts if 'results' was just list of per-pair summaries...
    # Wait, previous loop aggregated per-pair summaries. We need raw trade list.
    # Let's refactor the loop to store raw trades.
    
    all_trades_list = []
    
    for pair in PAIRS:
        if pair not in prices_oos.columns: continue
        
        zl = lsq_oos[f"{pair}_Z"]
        zu = usd_oos[f"{pair}_Z"]
        p = prices_oos[pair]
        
        # DEFINITION: Mutually Exclusive Classes
        both_mask = (zl.abs() >= Z_THRESHOLD) & (zu.abs() >= Z_THRESHOLD) & (np.sign(zl) == np.sign(zu))
        conflict_mask = (zl.abs() >= Z_THRESHOLD) & (zu.abs() >= Z_THRESHOLD) & (np.sign(zl) != np.sign(zu))
        usd_only_mask = (zu.abs() >= Z_THRESHOLD) & (~both_mask) & (~conflict_mask)
        lsq_only_mask = (zl.abs() >= Z_THRESHOLD) & (~both_mask) & (~conflict_mask)
        
        for name, mask, full_z in [
            ("Both", zl.where(both_mask), zl), 
            ("USD_Only", zu.where(usd_only_mask), zu), 
            ("LSQ_Only", zl.where(lsq_only_mask), zl),
            ("Conflict", zl.where(conflict_mask), zl)
        ]:
            trades = simulate_trades(
                p,
                mask,
                full_z,
                pair,
                no_entry_mask=no_entry_mask,
                force_exit_mask=force_exit_mask
            )
            for t in trades:
                t["class"] = name
                t["pair"] = pair
                all_trades_list.append(t)

    trade_df = pd.DataFrame(all_trades_list)
    
    print("\n=== Hardened V3 Audit Results (Cost-Adjusted & Exclusive & Global) ===")
    
    if trade_df.empty:
        print("No trades found.")
        return

    for cls in ["Both", "USD_Only", "LSQ_Only", "Conflict"]:
        sub = trade_df[trade_df["class"] == cls]
        if sub.empty: continue
        
        total_n = len(sub)
        n_wins = sub["raw_acc"].sum()
        n_loss = total_n - n_wins
        accuracy = n_wins / total_n
        
        total_pnl = sub["net_bps"].sum()
        avg_pnl = sub["net_bps"].mean()
        avg_dur = sub["duration"].mean()
        
        avg_win = sub[sub["raw_acc"] == 1]["net_bps"].mean() if n_wins > 0 else 0
        avg_loss = sub[sub["raw_acc"] == 0]["net_bps"].mean() if n_loss > 0 else 0
        
        print(f"\n[{cls}]")
        print(f"  Signals (n):   {total_n}")
        print(f"  Accuracy:      {accuracy:.2%} (W={n_wins}, L={n_loss})")
        print(f"  Avg Win/Loss:  {avg_win:.1f} / {avg_loss:.1f} BPS")
        print(f"  Total Net PnL: {total_pnl:.1f} BPS")
        print(f"  Avg Net / T:   {avg_pnl:.2f} BPS")
        print(f"  Avg Duration:  {avg_dur:.1f} bars")

    print("\nAudit V3 Complete.")

if __name__ == "__main__":
    run_hifi_v3_audit()
