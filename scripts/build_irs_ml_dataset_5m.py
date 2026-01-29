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
RESAMPLE_CACHE = os.getenv(
    "IRS_RESAMPLE_CACHE",
    f"data/ml/features_ohlc_realistic_resampled/prices_{TF_LABEL}.parquet",
)

# Z calibration + thresholding
USE_GLOBAL_Z_SCALE = True
THRESHOLD_MODE = "target_tail"
TARGET_TAIL_PCT = 4.55
THRESHOLD_WINDOW_BARS = 200

# Exit rules (mean-reversion)
EXIT_Z_ENV = os.getenv("IRS_EXIT_Z")
MEAN_EXIT_Z = None if (EXIT_Z_ENV is None or EXIT_Z_ENV.lower() == "none") else float(EXIT_Z_ENV)
MEAN_MAX_HOLD_HOURS = float(os.getenv("IRS_MAX_HOLD_HOURS", "24"))

# Production-safe filters (entry gating + optional forced exits)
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

OUT_PATH = os.getenv("IRS_OUT_PATH", f"data/processed/irs_ml_trades_{TF_LABEL}.parquet")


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


def compute_threshold_series(z_series: pd.Series) -> pd.Series:
    if THRESHOLD_MODE != "target_tail":
        return pd.Series(np.full(len(z_series), 2.0), index=z_series.index)
    window = THRESHOLD_WINDOW_BARS or Z_WINDOW_BARS
    minp = max(1, window // 4)
    abs_z = z_series.abs()
    q = 1.0 - (TARGET_TAIL_PCT / 100.0)
    thr = abs_z.rolling(window=window, min_periods=minp).quantile(q).shift(1)
    return thr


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

    mean_max_hold_bars = max(1, int(MEAN_MAX_HOLD_HOURS / TF_HOURS))

    # Precompute simple features per pair
    feat = {}
    for pair in pairs:
        close = prices_oos[pair]
        ret_1 = close.pct_change(1, fill_method=None)
        ret_3 = close.pct_change(3, fill_method=None)
        ret_12 = close.pct_change(12, fill_method=None)
        vol_48 = ret_1.rolling(48, min_periods=12).std()
        vol_288 = ret_1.rolling(288, min_periods=72).std()
        feat[pair] = {
            "ret_1": ret_1,
            "ret_3": ret_3,
            "ret_12": ret_12,
            "vol_48": vol_48,
            "vol_288": vol_288,
        }

    # Threshold series per pair
    thr_lsq = {}
    thr_usd = {}
    for pair in pairs:
        z_l = lsq_oos.get(f"{pair}_Z")
        z_u = usd_oos.get(f"{pair}_Z")
        if z_l is not None:
            thr_lsq[pair] = compute_threshold_series(z_l)
        if z_u is not None:
            thr_usd[pair] = compute_threshold_series(z_u)

    state = {}
    for pair in pairs:
        state[pair] = {
            "in_pos": False,
            "direction": 0,
            "bucket": None,
            "hold": 0,
            "entry_time": None,
            "entry_price": None,
            "entry_z": None,
            "entry_gap_bps": None,
            "entry_usd_z": None,
            "entry_thr_lsq": None,
            "entry_thr_usd": None,
            "entry_feats": None,
        }

    trades = []
    idx = prices_oos.index
    for i in range(1, len(idx)):
        ts = idx[i]

        # Update holds (match audit behavior: only count bars with valid prices)
        for pair in pairs:
            st = state[pair]
            if st["in_pos"]:
                p_prev = prices_oos[pair].iloc[i - 1]
                p_cur = prices_oos[pair].iloc[i]
                if pd.isna(p_prev) or pd.isna(p_cur):
                    continue
                st["hold"] += 1

        # Exits
        for pair in pairs:
            st = state[pair]
            if not st["in_pos"]:
                continue
            z = lsq_oos.get(f"{pair}_Z")
            if z is None or i >= len(z):
                continue
            z_val = z.iloc[i]
            if pd.isna(z_val):
                continue

            exit_cond = False
            exit_reason = None
            if force_exit_mask.iloc[i]:
                exit_cond = True
                exit_reason = "forced"
            if MEAN_EXIT_Z is not None:
                if st["direction"] == 1 and z_val >= MEAN_EXIT_Z:
                    exit_cond = True
                    exit_reason = "z_retrace"
                elif st["direction"] == -1 and z_val <= -MEAN_EXIT_Z:
                    exit_cond = True
                    exit_reason = "z_retrace"
            if st["hold"] >= mean_max_hold_bars:
                exit_cond = True
                exit_reason = exit_reason or "time_stop"

            if exit_cond:
                exit_price = prices_oos[pair].iloc[i]
                entry_price = st["entry_price"]
                ret = (exit_price / entry_price - 1.0) * st["direction"]
                gross_bps = ret * 10000.0
                net_bps = gross_bps - SPREAD_BPS
                hold_bars = st["hold"]
                hold_hours = hold_bars * TF_HOURS

                row = {
                    "pair": pair,
                    "bucket": st["bucket"],
                    "direction": st["direction"],
                    "entry_time": st["entry_time"],
                    "exit_time": ts,
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "hold_bars": hold_bars,
                    "hold_hours": hold_hours,
                    "exit_reason": exit_reason,
                    "gross_bps": gross_bps,
                    "net_bps": net_bps,
                    "is_oos": st["entry_time"] >= pd.Timestamp(OOS_START, tz=st["entry_time"].tz),
                    "entry_z": st["entry_z"],
                    "entry_abs_z": abs(st["entry_z"]) if st["entry_z"] is not None else np.nan,
                    "entry_gap_bps": st["entry_gap_bps"],
                    "entry_abs_gap_bps": abs(st["entry_gap_bps"]) if st["entry_gap_bps"] is not None else np.nan,
                    "entry_usd_z": st["entry_usd_z"],
                    "entry_thr_lsq": st["entry_thr_lsq"],
                    "entry_thr_usd": st["entry_thr_usd"],
                }
                if st["entry_feats"]:
                    row.update(st["entry_feats"])
                trades.append(row)

                st["in_pos"] = False
                st["direction"] = 0
                st["bucket"] = None
                st["hold"] = 0
                st["entry_time"] = None
                st["entry_price"] = None
                st["entry_z"] = None
                st["entry_gap_bps"] = None
                st["entry_usd_z"] = None
                st["entry_thr_lsq"] = None
                st["entry_thr_usd"] = None
                st["entry_feats"] = None

        # Entries
        if no_entry_mask.iloc[i]:
            continue
        for pair in pairs:
            st = state[pair]
            if st["in_pos"]:
                continue
            zl = lsq_oos.get(f"{pair}_Z")
            sl = lsq_oos.get(f"{pair}_SIGNAL")
            su = usd_oos.get(f"{pair}_SIGNAL")
            gap = lsq_oos.get(f"{pair}_GAP_BPS")
            z_u = usd_oos.get(f"{pair}_Z")
            if zl is None or sl is None or su is None or gap is None or z_u is None:
                continue
            if i >= len(zl) or i >= len(sl) or i >= len(su) or i >= len(gap) or i >= len(z_u):
                continue
            z_l = zl.iloc[i]
            s_l = sl.iloc[i]
            s_u = su.iloc[i]
            g_bps = gap.iloc[i]
            z_u_val = z_u.iloc[i]
            if pd.isna(z_l) or pd.isna(s_l) or pd.isna(s_u) or pd.isna(g_bps) or pd.isna(z_u_val):
                continue

            both_mask = (s_l != 0) and (s_u != 0) and (np.sign(s_l) == np.sign(s_u))
            conflict_mask = (s_l != 0) and (s_u != 0) and (np.sign(s_l) != np.sign(s_u))
            lsq_only_mask = (s_l != 0) and (not both_mask) and (not conflict_mask)

            if both_mask or lsq_only_mask:
                bucket = "Both" if both_mask else "LSQ_Only"
                st["in_pos"] = True
                st["direction"] = int(np.sign(s_l))
                st["bucket"] = bucket
                st["hold"] = 0
                st["entry_time"] = ts
                st["entry_price"] = prices_oos[pair].iloc[i]
                st["entry_z"] = float(z_l)
                st["entry_gap_bps"] = float(g_bps)
                st["entry_usd_z"] = float(z_u_val)
                st["entry_thr_lsq"] = float(thr_lsq[pair].iloc[i]) if pair in thr_lsq else np.nan
                st["entry_thr_usd"] = float(thr_usd[pair].iloc[i]) if pair in thr_usd else np.nan

                st["entry_feats"] = {
                    "ret_1": float(feat[pair]["ret_1"].iloc[i]) if i < len(feat[pair]["ret_1"]) else np.nan,
                    "ret_3": float(feat[pair]["ret_3"].iloc[i]) if i < len(feat[pair]["ret_3"]) else np.nan,
                    "ret_12": float(feat[pair]["ret_12"].iloc[i]) if i < len(feat[pair]["ret_12"]) else np.nan,
                    "vol_48": float(feat[pair]["vol_48"].iloc[i]) if i < len(feat[pair]["vol_48"]) else np.nan,
                    "vol_288": float(feat[pair]["vol_288"].iloc[i]) if i < len(feat[pair]["vol_288"]) else np.nan,
                }

    if not trades:
        raise RuntimeError("No trades generated.")

    out_df = pd.DataFrame(trades)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    out_df.to_parquet(OUT_PATH, index=False)

    oos_trades = out_df[out_df["is_oos"]]
    print(f"Saved {len(out_df)} trades to {OUT_PATH}")
    print(f"OOS trades (>= {OOS_START}): {len(oos_trades)}")


if __name__ == "__main__":
    main()
