import os
import sys
import glob
import numpy as np
import pandas as pd
import polars as pl

# Add project root
sys.path.append(os.getcwd())

from src.strategy.irs_generator import IRSGenerator
from src.strategy.news_filter import NewsFilter

# --- CONFIG ---
TIMEFRAMES = {
    "15m": 0.25,
    "1h": 1.0,
    "4h": 4.0,
}
OOS_START = "2024-01-01"
Z_THRESHOLD = 2.0
MAX_HOLD_HOURS = 24
MIN_GAP_BPS = 25.0
SPREAD_BPS = 1.0

# Exit levels
EXIT_Z_MEAN = 0.0
EXIT_Z_TREND = 1.0
EXIT_Z_TREND_TIGHT = 0.5

# Production-safe filters (entry gating + optional forced exits)
APPLY_NEWS_FILTER = True
NEWS_BUFFER_MINUTES = 30
FORCE_FLAT_ON_NEWS = False

APPLY_WEEKEND_FILTER = True
FRIDAY_CUTOFF_UTC = "20:00"  # HH:MM
SUNDAY_OPEN_UTC = "21:00"    # HH:MM
FORCE_FLAT_ON_WEEKEND = False

PAIRS = [
    "EURUSD", "GBPUSD", "USDJPY", "USDCAD", "AUDUSD", "NZDUSD", "USDCHF",
    "XAUUSD", "XAGUSD", "XBRUSD"
]


def load_prices() -> pd.DataFrame:
    files = sorted(glob.glob("data/ml/features_ohlc_realistic/*.parquet"))
    dfs = []
    for f in files:
        pair = os.path.basename(f).replace("_ohlc.parquet", "")
        if pair == "XTIUSD":
            continue
        df = pl.read_parquet(f).select(["timestamp", "close"]).with_columns(pl.lit(pair).alias("pair"))
        dfs.append(df)
    if not dfs:
        raise RuntimeError("No OHLC files found in data/ml/features_ohlc_realistic")
    full_df = pl.concat(dfs).pivot(index="timestamp", on="pair", values="close")
    return full_df.sort("timestamp").to_pandas().set_index("timestamp")


def resample_prices(prices: pd.DataFrame, tf_label: str) -> pd.DataFrame:
    if tf_label == "15m":
        return prices
    rule = {"1h": "1h", "4h": "4h"}.get(tf_label)
    if not rule:
        raise ValueError(f"Unsupported timeframe: {tf_label}")
    return prices.resample(rule).last()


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
    df = pl.DataFrame({"timestamp": index.to_list()})
    filtered = nf.apply_filter(df, timestamp_col="timestamp", buffer_minutes=NEWS_BUFFER_MINUTES)
    return pd.Series(filtered["news_restricted"].to_list(), index=index)


def simulate_trades(price_series, signal_mask, full_z_series, exit_z, max_hold_bars, mode, no_entry_mask=None, force_exit_mask=None):
    trades = []
    in_pos = False
    entry_idx = None
    direction = 0
    entry_price = 0.0

    if no_entry_mask is None:
        no_entry_mask = pd.Series(False, index=price_series.index)
    if force_exit_mask is None:
        force_exit_mask = pd.Series(False, index=price_series.index)

    common = pd.concat(
        [price_series, signal_mask, full_z_series, no_entry_mask, force_exit_mask],
        axis=1
    ).dropna(subset=[price_series.name, full_z_series.name])
    if common.empty:
        return []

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
            if not pd.isna(m) and not no_entry.iloc[i]:
                in_pos = True
                entry_idx = i
                if mode == "trend":
                    direction = np.sign(m)
                else:
                    direction = -np.sign(m)
                entry_price = p
        else:
            exit_cond = False
            duration = i - entry_idx

            if force_exit.iloc[i]:
                exit_cond = True
                exit_reason = "forced"

            if mode == "trend":
                if direction == 1 and z <= exit_z:
                    exit_cond = True
                    exit_reason = "z_retrace"
                elif direction == -1 and z >= -exit_z:
                    exit_cond = True
                    exit_reason = "z_retrace"
            else:
                if direction == 1 and z >= exit_z:
                    exit_cond = True
                    exit_reason = "z_retrace"
                elif direction == -1 and z <= -exit_z:
                    exit_cond = True
                    exit_reason = "z_retrace"

            if duration >= max_hold_bars:
                exit_cond = True
                exit_reason = "time_stop"

            if exit_cond:
                exit_price = p
                raw_ret = (exit_price / entry_price - 1) * direction
                net_ret_bps = (raw_ret * 10000) - SPREAD_BPS
                trades.append({
                    "net_bps": net_ret_bps,
                    "raw_acc": 1 if raw_ret > 0 else 0,
                    "duration": duration,
                    "exit_reason": exit_reason,
                })
                in_pos = False

    return trades


def summarize_trades(trades: list[dict]) -> dict:
    if not trades:
        return {"n": 0}
    df = pd.DataFrame(trades)
    wins = int(df["raw_acc"].sum())
    n = len(df)
    reasons = df["exit_reason"].value_counts(normalize=True).to_dict()
    return {
        "n": n,
        "acc": wins / n if n else 0.0,
        "net_bps": df["net_bps"].sum(),
        "avg_bps": df["net_bps"].mean(),
        "avg_dur": df["duration"].mean(),
        "exit_reasons": reasons,
    }


def run_for_timeframe(tf_label: str, tf_hours: float, prices: pd.DataFrame) -> list[dict]:
    prices_tf = resample_prices(prices, tf_label)
    prices_tf = prices_tf[prices_tf.index >= "2023-01-01"]

    gen_lsq = IRSGenerator(timeframe_hours=tf_hours, index_mode="lsq", loo_scope="all", min_gap_bps=MIN_GAP_BPS)
    gen_usd = IRSGenerator(timeframe_hours=tf_hours, index_mode="usd_legs", min_gap_bps=MIN_GAP_BPS)

    sig_lsq = gen_lsq.generate_signals(prices_tf)
    sig_usd = gen_usd.generate_signals(prices_tf)

    prices_oos = prices_tf[prices_tf.index >= OOS_START]
    lsq_oos = sig_lsq[sig_lsq.index >= OOS_START]
    usd_oos = sig_usd[sig_usd.index >= OOS_START]

    no_entry_mask = pd.Series(False, index=prices_oos.index)
    force_exit_mask = pd.Series(False, index=prices_oos.index)

    if APPLY_NEWS_FILTER:
        news_mask = build_news_mask(prices_oos.index)
        no_entry_mask |= news_mask
        if FORCE_FLAT_ON_NEWS:
            force_exit_mask |= news_mask

    if APPLY_WEEKEND_FILTER:
        weekend_mask = build_weekend_mask(prices_oos.index)
        no_entry_mask |= weekend_mask
        if FORCE_FLAT_ON_WEEKEND:
            force_exit_mask |= weekend_mask

    max_hold_bars = max(1, int(MAX_HOLD_HOURS / tf_hours))

    rows = []
    for strategy in ["baseline", "flip_both", "flip_both_tight", "hybrid"]:
        class_trades = {"Both": [], "USD_Only": [], "LSQ_Only": []}

        for pair in PAIRS:
            if pair not in prices_oos.columns:
                continue
            zl = lsq_oos[f"{pair}_Z"]
            zu = usd_oos[f"{pair}_Z"]
            p = prices_oos[pair]

            both_mask = (zl.abs() >= Z_THRESHOLD) & (zu.abs() >= Z_THRESHOLD) & (np.sign(zl) == np.sign(zu))
            conflict_mask = (zl.abs() >= Z_THRESHOLD) & (zu.abs() >= Z_THRESHOLD) & (np.sign(zl) != np.sign(zu))
            usd_only_mask = (zu.abs() >= Z_THRESHOLD) & (~both_mask) & (~conflict_mask)
            lsq_only_mask = (zl.abs() >= Z_THRESHOLD) & (~both_mask) & (~conflict_mask)

            for name, mask, full_z in [
                ("Both", zl.where(both_mask), zl),
                ("USD_Only", zu.where(usd_only_mask), zu),
                ("LSQ_Only", zl.where(lsq_only_mask), zl),
            ]:
                if strategy in ("flip_both", "flip_both_tight") and name == "Both":
                    mode = "trend"
                    exit_z = EXIT_Z_TREND if strategy == "flip_both" else EXIT_Z_TREND_TIGHT
                elif strategy == "hybrid":
                    if name == "Both":
                        mode = "trend"
                        exit_z = EXIT_Z_TREND_TIGHT
                    elif name == "LSQ_Only":
                        mode = "mean"
                        exit_z = EXIT_Z_MEAN
                    else:
                        continue
                else:
                    mode = "mean"
                    exit_z = EXIT_Z_MEAN

                trades = simulate_trades(
                    p,
                    mask,
                    full_z,
                    exit_z=exit_z,
                    max_hold_bars=max_hold_bars,
                    mode=mode,
                    no_entry_mask=no_entry_mask,
                    force_exit_mask=force_exit_mask,
                )
                class_trades[name].extend(trades)

        for cls, trades in class_trades.items():
            stats = summarize_trades(trades)
            rows.append({
                "timeframe": tf_label,
                "strategy": strategy,
                "class": cls,
                "trades": stats.get("n", 0),
                "accuracy": stats.get("acc", 0.0),
                "total_net_bps": stats.get("net_bps", 0.0),
                "avg_net_bps": stats.get("avg_bps", 0.0),
                "avg_duration": stats.get("avg_dur", 0.0),
                "max_hold_bars": max_hold_bars,
                "exit_reasons": stats.get("exit_reasons", {}),
            })

    return rows


def main() -> None:
    print("=== IRS Dual-Regime Flip Test (Production-Safe Filters) ===")
    prices = load_prices()
    print(f"Loaded price panel: {prices.index.min()} to {prices.index.max()} ({len(prices)} rows)")

    all_rows = []
    for tf_label, tf_hours in TIMEFRAMES.items():
        print(f"Running timeframe: {tf_label}")
        all_rows.extend(run_for_timeframe(tf_label, tf_hours, prices))

    out_df = pd.DataFrame(all_rows)
    out_path = "docs/irs_dual_regime_flip_summary.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
