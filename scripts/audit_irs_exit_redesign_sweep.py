import os
import sys
import numpy as np
import pandas as pd
import polars as pl

sys.path.append(os.getcwd())

from src.strategy.irs_generator import IRSGenerator
from src.strategy.news_filter import NewsFilter

TF_LABEL = os.getenv("IRS_TF_LABEL", "5m")
TF_HOURS_MAP = {
    "5m": 1.0 / 12.0,
    "15m": 0.25,
    "1h": 1.0,
    "4h": 4.0,
}
TF_HOURS = TF_HOURS_MAP.get(TF_LABEL, 1.0 / 12.0)
OOS_START = "2024-01-01"
MIN_GAP_BPS = 25.0
Z_WINDOW_BARS = 200
SPREAD_BPS = 1.0
ENTRY_MODE = os.getenv("IRS_ENTRY_MODE", "mean_reversion").strip().lower()
RESAMPLE_CACHE = os.getenv(
    "IRS_RESAMPLE_CACHE",
    f"data/ml/features_ohlc_realistic_resampled/prices_{TF_LABEL}.parquet",
)

# Z calibration + thresholding (same as audit)
USE_GLOBAL_Z_SCALE = True
THRESHOLD_MODE = "target_tail"
TARGET_TAIL_PCT = 4.55
THRESHOLD_WINDOW_BARS = 200

# Production-safe entry filters
APPLY_NEWS_FILTER = True
NEWS_BUFFER_MINUTES = 30
FORCE_FLAT_ON_NEWS = False

APPLY_WEEKEND_FILTER = True
FRIDAY_CUTOFF_UTC = "20:00"
SUNDAY_OPEN_UTC = "21:00"
FORCE_FLAT_ON_WEEKEND = False

PAIRS = [
    "EURUSD", "GBPUSD", "USDJPY", "USDCAD", "AUDUSD", "NZDUSD", "USDCHF",
    "XAUUSD", "XAGUSD", "XBRUSD"
]
EXCLUDE_PAIRS = set(p.strip() for p in os.getenv("IRS_EXCLUDE_PAIRS", "XAUUSD,XAGUSD,XBRUSD").split(",") if p.strip())

EXIT_CONFIGS = [
    ("z0_t24", 0.0, 24),
    ("z0.5_t24", 0.5, 24),
    ("z1_t24", 1.0, 24),
    ("z0_t12", 0.0, 12),
    ("z0_t48", 0.0, 48),
    ("z0.5_t48", 0.5, 48),
    ("time_t24", None, 24),
    ("time_t48", None, 48),
]

OUT_PATH = os.getenv("IRS_OUT_PATH", f"docs/irs_exit_redesign_sweep_{TF_LABEL}.csv")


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


def pooled_z_std(sig_df: pd.DataFrame, pairs: list[str]) -> float:
    z_cols = [f"{p}_Z" for p in pairs if f"{p}_Z" in sig_df.columns]
    if not z_cols:
        return float("nan")
    pooled = pd.concat([sig_df[c] for c in z_cols], axis=0).dropna()
    if pooled.empty:
        return float("nan")
    return float(pooled.std())


def main() -> None:
    if not os.path.exists(RESAMPLE_CACHE):
        raise RuntimeError(f"Missing cache: {RESAMPLE_CACHE}")

    prices_tf = pd.read_parquet(RESAMPLE_CACHE)
    prices_tf["timestamp"] = pd.to_datetime(prices_tf["timestamp"])
    prices_tf = prices_tf.set_index("timestamp").sort_index()

    pairs = [p for p in PAIRS if p in prices_tf.columns and p not in EXCLUDE_PAIRS]
    if not pairs:
        raise RuntimeError("No configured pairs found in cache")

    prices_tf = prices_tf[prices_tf.index >= "2023-01-01"]

    base_lsq = IRSGenerator(
        timeframe_hours=TF_HOURS,
        index_mode="lsq",
        loo_scope="all",
        min_gap_bps=MIN_GAP_BPS,
        z_window_bars=Z_WINDOW_BARS,
    )
    base_usd = IRSGenerator(
        timeframe_hours=TF_HOURS,
        index_mode="usd_legs",
        min_gap_bps=MIN_GAP_BPS,
        z_window_bars=Z_WINDOW_BARS,
    )

    sig_lsq_base = base_lsq.generate_signals(prices_tf)
    sig_usd_base = base_usd.generate_signals(prices_tf)

    scale_lsq = None
    scale_usd = None
    if USE_GLOBAL_Z_SCALE:
        scale_lsq = pooled_z_std(sig_lsq_base[sig_lsq_base.index < OOS_START], pairs)
        scale_usd = pooled_z_std(sig_usd_base[sig_usd_base.index < OOS_START], pairs)

    gen_lsq = IRSGenerator(
        timeframe_hours=TF_HOURS,
        index_mode="lsq",
        loo_scope="all",
        min_gap_bps=MIN_GAP_BPS,
        z_window_bars=Z_WINDOW_BARS,
        z_global_scale=scale_lsq,
        threshold_mode=THRESHOLD_MODE,
        target_tail_pct=TARGET_TAIL_PCT,
        threshold_window_bars=THRESHOLD_WINDOW_BARS,
    )
    gen_usd = IRSGenerator(
        timeframe_hours=TF_HOURS,
        index_mode="usd_legs",
        min_gap_bps=MIN_GAP_BPS,
        z_window_bars=Z_WINDOW_BARS,
        z_global_scale=scale_usd,
        threshold_mode=THRESHOLD_MODE,
        target_tail_pct=TARGET_TAIL_PCT,
        threshold_window_bars=THRESHOLD_WINDOW_BARS,
    )

    sig_lsq = gen_lsq.generate_signals(prices_tf)
    sig_usd = gen_usd.generate_signals(prices_tf)

    oos_idx = prices_tf.index >= OOS_START
    prices_oos = prices_tf[oos_idx]
    lsq_oos = sig_lsq[oos_idx]
    usd_oos = sig_usd[oos_idx]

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

    price_arr = {p: prices_oos[p].to_numpy() for p in pairs}
    z_arr = {p: lsq_oos[f"{p}_Z"].to_numpy() for p in pairs if f"{p}_Z" in lsq_oos.columns}
    sl_arr = {p: lsq_oos[f"{p}_SIGNAL"].to_numpy() for p in pairs if f"{p}_SIGNAL" in lsq_oos.columns}
    su_arr = {p: usd_oos[f"{p}_SIGNAL"].to_numpy() for p in pairs if f"{p}_SIGNAL" in usd_oos.columns}

    idx = prices_oos.index

    rows = []
    for name, exit_z, max_hold_hours in EXIT_CONFIGS:
        max_hold_bars = max(1, int(max_hold_hours / TF_HOURS))
        state = {}
        for pair in pairs:
            state[pair] = {
                "in_pos": False,
                "direction": 0,
                "bucket": None,
                "hold": 0,
                "entry_price": None,
                "entry_idx": None,
            }

        trades = []
        for i in range(1, len(idx)):
            if force_exit_mask.iloc[i]:
                # forced exit for all open positions
                for pair in pairs:
                    st = state[pair]
                    if not st["in_pos"]:
                        continue
                    exit_price = price_arr[pair][i]
                    if np.isnan(exit_price):
                        continue
                    ret = (exit_price / st["entry_price"] - 1.0) * st["direction"]
                    net_bps = ret * 10000.0 - SPREAD_BPS
                    trades.append({
                        "bucket": st["bucket"],
                        "net_bps": net_bps,
                        "hold_bars": st["hold"],
                        "exit_reason": "forced",
                    })
                    st["in_pos"] = False
                    st["direction"] = 0
                    st["bucket"] = None
                    st["hold"] = 0
                    st["entry_price"] = None
                    st["entry_idx"] = None

            # Update holds (only when prices are valid)
            for pair in pairs:
                st = state[pair]
                if not st["in_pos"]:
                    continue
                p_prev = price_arr[pair][i - 1]
                p_cur = price_arr[pair][i]
                if np.isnan(p_prev) or np.isnan(p_cur):
                    continue
                st["hold"] += 1

            # Exits
            for pair in pairs:
                st = state[pair]
                if not st["in_pos"]:
                    continue
                z_val = z_arr[pair][i]
                if np.isnan(z_val):
                    continue
                exit_cond = False
                exit_reason = None
                if exit_z is not None:
                    if ENTRY_MODE == "continuation":
                        if st["direction"] == 1 and z_val <= exit_z:
                            exit_cond = True
                            exit_reason = "z_retrace"
                        elif st["direction"] == -1 and z_val >= -exit_z:
                            exit_cond = True
                            exit_reason = "z_retrace"
                    else:
                        if st["direction"] == 1 and z_val >= exit_z:
                            exit_cond = True
                            exit_reason = "z_retrace"
                        elif st["direction"] == -1 and z_val <= -exit_z:
                            exit_cond = True
                            exit_reason = "z_retrace"
                if st["hold"] >= max_hold_bars:
                    exit_cond = True
                    exit_reason = exit_reason or "time_stop"

                if exit_cond:
                    exit_price = price_arr[pair][i]
                    if np.isnan(exit_price):
                        continue
                    ret = (exit_price / st["entry_price"] - 1.0) * st["direction"]
                    net_bps = ret * 10000.0 - SPREAD_BPS
                    trades.append({
                        "bucket": st["bucket"],
                        "net_bps": net_bps,
                        "hold_bars": st["hold"],
                        "exit_reason": exit_reason,
                    })
                    st["in_pos"] = False
                    st["direction"] = 0
                    st["bucket"] = None
                    st["hold"] = 0
                    st["entry_price"] = None
                    st["entry_idx"] = None

            # Entries
            if no_entry_mask.iloc[i]:
                continue
            for pair in pairs:
                st = state[pair]
                if st["in_pos"]:
                    continue
                s_l = sl_arr[pair][i]
                s_u = su_arr[pair][i]
                z_val = z_arr[pair][i]
                if np.isnan(s_l) or np.isnan(s_u) or np.isnan(z_val):
                    continue
                if s_l == 0:
                    continue
                both_mask = (s_u != 0) and (np.sign(s_l) == np.sign(s_u))
                conflict_mask = (s_u != 0) and (np.sign(s_l) != np.sign(s_u))
                lsq_only_mask = (s_u == 0) and (s_l != 0)
                if conflict_mask:
                    continue
                if both_mask or lsq_only_mask:
                    entry_price = price_arr[pair][i]
                    if np.isnan(entry_price):
                        continue
                    st["in_pos"] = True
                    direction = int(np.sign(s_l))
                    if ENTRY_MODE == "continuation":
                        direction *= -1
                    st["direction"] = direction
                    st["bucket"] = "Both" if both_mask else "LSQ_Only"
                    st["hold"] = 0
                    st["entry_price"] = entry_price
                    st["entry_idx"] = i

        if not trades:
            continue
        df = pd.DataFrame(trades)
        total_trades = len(df)
        mean_net = df["net_bps"].mean()
        median_net = df["net_bps"].median()
        win_rate = (df["net_bps"] > 0).mean()
        total_net = df["net_bps"].sum()
        avg_hold = df["hold_bars"].mean()
        pct_time = (df["exit_reason"] == "time_stop").mean()
        pct_z = (df["exit_reason"] == "z_retrace").mean()

        rows.append({
            "config": name,
            "exit_z": exit_z if exit_z is not None else np.nan,
            "max_hold_hours": max_hold_hours,
            "trades": total_trades,
            "mean_net_bps": mean_net,
            "median_net_bps": median_net,
            "total_net_bps": total_net,
            "win_rate": win_rate,
            "avg_hold_bars": avg_hold,
            "pct_time_stop": pct_time,
            "pct_z_exit": pct_z,
        })

    out_df = pd.DataFrame(rows).sort_values(["mean_net_bps", "total_net_bps"], ascending=False)
    out_df.to_csv(OUT_PATH, index=False)
    print(f"Saved sweep: {OUT_PATH}")


if __name__ == "__main__":
    main()
