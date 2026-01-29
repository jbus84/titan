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
    "5m": 1.0 / 12.0,
    "15m": 0.25,
    "1h": 1.0,
    "4h": 4.0,
}
TIMEFRAMES_OVERRIDE = os.getenv("IRS_TIMEFRAMES")
OOS_START = "2024-01-01"
Z_THRESHOLD = 2.0
MIN_GAP_BPS = 25.0
SPREAD_BPS = 1.0
Z_WINDOW_BARS = 200
RESAMPLE_CACHE_DIR = "data/ml/features_ohlc_realistic_resampled"

# Z calibration
USE_GLOBAL_Z_SCALE = True
THRESHOLD_MODE = "target_tail"  # "fixed" or "target_tail"
TARGET_TAIL_PCT = 4.55
THRESHOLD_WINDOW_BARS = 200

# Hybrid rules
TREND_EXIT_Z = 1.0
MEAN_EXIT_Z = 0.0
TREND_MAX_HOLD_HOURS = 168  # 7 days
MEAN_MAX_HOLD_HOURS = 24    # 1 day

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
EXCLUDE_PAIRS = set(p.strip() for p in os.getenv("IRS_EXCLUDE_PAIRS", "XAUUSD,XAGUSD,XBRUSD").split(",") if p.strip())


# --- Helpers ---

def load_prices_resampled(tf_label: str) -> pd.DataFrame:
    rule_map = {
        "1m": "1min",
        "5m": "5min",
        "15m": "15min",
        "1h": "1h",
        "4h": "4h",
    }
    rule = rule_map.get(tf_label)
    if rule is None:
        raise ValueError(f"Unsupported timeframe: {tf_label}")
    os.makedirs(RESAMPLE_CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(RESAMPLE_CACHE_DIR, f"prices_{tf_label}.parquet")
    files = sorted(glob.glob("data/ml/features_ohlc_realistic/*.parquet"))
    if not files:
        raise RuntimeError("No OHLC files found in data/ml/features_ohlc_realistic")
    if os.path.exists(cache_path):
        cache_mtime = os.path.getmtime(cache_path)
        src_mtime = max(os.path.getmtime(f) for f in files)
        if cache_mtime >= src_mtime:
            cached = pd.read_parquet(cache_path)
            cached["timestamp"] = pd.to_datetime(cached["timestamp"])
            return cached.set_index("timestamp")
    dfs = []
    for f in files:
        pair = os.path.basename(f).replace("_ohlc.parquet", "")
        if pair == "XTIUSD":
            continue
        df = pd.read_parquet(f, columns=["timestamp", "close"])
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").set_index("timestamp")
        df = df["close"].resample(rule).last().to_frame(pair)
        dfs.append(df)
    full_df = pd.concat(dfs, axis=1).sort_index()
    full_df.reset_index().to_parquet(cache_path, index=False)
    return full_df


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


def annualize_factor(index: pd.DatetimeIndex) -> float:
    if len(index) < 2:
        return 0.0
    years = (index[-1] - index[0]).total_seconds() / (365.25 * 24 * 3600)
    if years <= 0:
        return 0.0
    return len(index) / years


def compute_metrics(returns: pd.Series, index: pd.DatetimeIndex) -> dict:
    if returns.empty:
        return {}
    r = returns.fillna(0.0)
    ann_factor = annualize_factor(index)

    mean_r = r.mean()
    std_r = r.std()
    sharpe = np.nan
    if std_r > 0 and ann_factor > 0:
        sharpe = (mean_r / std_r) * np.sqrt(ann_factor)

    downside = r[r < 0]
    sortino = np.nan
    if len(downside) > 1:
        down_std = downside.std()
        if down_std > 0 and ann_factor > 0:
            sortino = (mean_r / down_std) * np.sqrt(ann_factor)

    # Equity curve + drawdown
    eq = (1.0 + r).cumprod()
    peak = eq.cummax()
    dd = (eq / peak - 1.0).min() if len(eq) else 0.0

    years = (index[-1] - index[0]).total_seconds() / (365.25 * 24 * 3600)
    total_return = eq.iloc[-1] - 1.0
    ann_return = np.nan
    if years > 0:
        ann_return = (1.0 + total_return) ** (1.0 / years) - 1.0

    calmar = np.nan
    if ann_return is not None and dd < 0:
        calmar = ann_return / abs(dd)

    return {
        "ann_return": ann_return,
        "ann_vol": std_r * np.sqrt(ann_factor) if ann_factor > 0 else np.nan,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": dd,
        "calmar": calmar,
        "total_return": total_return,
    }


def run_for_timeframe(tf_label: str, tf_hours: float, prices_tf: pd.DataFrame) -> list[dict]:
    prices_tf = prices_tf[prices_tf.index >= "2023-01-01"]
    pairs = [p for p in PAIRS if p not in EXCLUDE_PAIRS]

    base_lsq = IRSGenerator(
        timeframe_hours=tf_hours,
        index_mode="lsq",
        loo_scope="all",
        min_gap_bps=MIN_GAP_BPS,
        z_window_bars=Z_WINDOW_BARS,
    )
    base_usd = IRSGenerator(
        timeframe_hours=tf_hours,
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
        timeframe_hours=tf_hours,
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
        timeframe_hours=tf_hours,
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

    trend_max_hold_bars = max(1, int(TREND_MAX_HOLD_HOURS / tf_hours))
    mean_max_hold_bars = max(1, int(MEAN_MAX_HOLD_HOURS / tf_hours))

    # Position state per pair
    state = {}
    for pair in pairs:
        state[pair] = {
            "in_pos": False,
            "direction": 0,
            "mode": None,  # "trend" or "mean"
            "bucket": None,  # "Both" or "LSQ_Only"
            "hold": 0,
        }

    # Bar-level returns (decimal) for each class
    rets_both_gross = []
    rets_both_ew = []
    rets_lsq_gross = []
    rets_lsq_ew = []
    rets_total_gross = []
    rets_total_ew = []
    open_count = []
    entry_counts = {"Both": 0, "LSQ_Only": 0, "Total": 0}
    exit_counts = {"Both": 0, "LSQ_Only": 0, "Total": 0}

    idx = prices_oos.index

    for i in range(1, len(idx)):
        bar_returns_both = []
        bar_returns_lsq = []
        bar_returns_all = []

        # 1) Apply PnL for open positions from t-1 to t
        for pair in pairs:
            if pair not in prices_oos.columns:
                continue
            st = state[pair]
            if not st["in_pos"]:
                continue
            p_prev = prices_oos[pair].iloc[i - 1]
            p_cur = prices_oos[pair].iloc[i]
            if pd.isna(p_prev) or pd.isna(p_cur):
                continue
            ret = (p_cur / p_prev - 1.0) * st["direction"]
            st["hold"] += 1
            if st["bucket"] == "Both":
                bar_returns_both.append(ret)
            else:
                bar_returns_lsq.append(ret)
            bar_returns_all.append(ret)

        # 2) Evaluate exits at t
        for pair in pairs:
            if pair not in prices_oos.columns:
                continue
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
            if force_exit_mask.iloc[i]:
                exit_cond = True
            if st["mode"] == "trend":
                if st["direction"] == 1 and z_val <= TREND_EXIT_Z:
                    exit_cond = True
                elif st["direction"] == -1 and z_val >= -TREND_EXIT_Z:
                    exit_cond = True
                if st["hold"] >= trend_max_hold_bars:
                    exit_cond = True
            else:
                if st["direction"] == 1 and z_val >= MEAN_EXIT_Z:
                    exit_cond = True
                elif st["direction"] == -1 and z_val <= -MEAN_EXIT_Z:
                    exit_cond = True
                if st["hold"] >= mean_max_hold_bars:
                    exit_cond = True

            if exit_cond:
                cost = - (SPREAD_BPS / 2) / 10000.0
                if st["bucket"] == "Both":
                    bar_returns_both.append(cost)
                else:
                    bar_returns_lsq.append(cost)
                bar_returns_all.append(cost)
                if st["bucket"] == "Both":
                    exit_counts["Both"] += 1
                elif st["bucket"] == "LSQ_Only":
                    exit_counts["LSQ_Only"] += 1
                exit_counts["Total"] += 1
                st["in_pos"] = False
                st["direction"] = 0
                st["mode"] = None
                st["bucket"] = None
                st["hold"] = 0

        # 3) Entries at t
        if not no_entry_mask.iloc[i]:
            for pair in pairs:
                if pair not in prices_oos.columns:
                    continue
                st = state[pair]
                if st["in_pos"]:
                    continue
                zl = lsq_oos.get(f"{pair}_Z")
                sl = lsq_oos.get(f"{pair}_SIGNAL")
                su = usd_oos.get(f"{pair}_SIGNAL")
                if zl is None or sl is None or su is None or i >= len(zl) or i >= len(sl) or i >= len(su):
                    continue
                z_l = zl.iloc[i]
                s_l = sl.iloc[i]
                s_u = su.iloc[i]
                if pd.isna(z_l) or pd.isna(s_l) or pd.isna(s_u):
                    continue

                both_mask = (s_l != 0) and (s_u != 0) and (np.sign(s_l) == np.sign(s_u))
                conflict_mask = (s_l != 0) and (s_u != 0) and (np.sign(s_l) != np.sign(s_u))
                lsq_only_mask = (s_l != 0) and (not both_mask) and (not conflict_mask)

                if both_mask:
                    st["in_pos"] = True
                    st["direction"] = int(np.sign(s_l))
                    st["mode"] = "mean"
                    st["bucket"] = "Both"
                    st["hold"] = 0
                    entry_counts["Both"] += 1
                    entry_counts["Total"] += 1
                    cost = - (SPREAD_BPS / 2) / 10000.0
                    bar_returns_both.append(cost)
                    bar_returns_all.append(cost)
                elif lsq_only_mask:
                    st["in_pos"] = True
                    st["direction"] = int(np.sign(s_l))
                    st["mode"] = "mean"
                    st["bucket"] = "LSQ_Only"
                    st["hold"] = 0
                    entry_counts["LSQ_Only"] += 1
                    entry_counts["Total"] += 1
                    cost = - (SPREAD_BPS / 2) / 10000.0
                    bar_returns_lsq.append(cost)
                    bar_returns_all.append(cost)

        # 4) Aggregate bar returns
        def _agg(returns_list):
            gross = float(np.sum(returns_list)) if returns_list else 0.0
            ew = float(np.mean(returns_list)) if returns_list else 0.0
            return gross, ew

        both_gross, both_ew = _agg(bar_returns_both)
        lsq_gross, lsq_ew = _agg(bar_returns_lsq)
        total_gross, total_ew = _agg(bar_returns_all)

        rets_both_gross.append(both_gross)
        rets_both_ew.append(both_ew)
        rets_lsq_gross.append(lsq_gross)
        rets_lsq_ew.append(lsq_ew)
        rets_total_gross.append(total_gross)
        rets_total_ew.append(total_ew)

    open_count.append(sum(1 for pair in pairs if state[pair]["in_pos"]))

    # Build series indexed to bar timestamps (skip first bar)
    ret_index = idx[1:]
    data = {
        "Both_gross": pd.Series(rets_both_gross, index=ret_index),
        "Both_ew": pd.Series(rets_both_ew, index=ret_index),
        "LSQ_gross": pd.Series(rets_lsq_gross, index=ret_index),
        "LSQ_ew": pd.Series(rets_lsq_ew, index=ret_index),
        "Total_gross": pd.Series(rets_total_gross, index=ret_index),
        "Total_ew": pd.Series(rets_total_ew, index=ret_index),
    }

    # Exposure stats
    open_count_series = pd.Series(open_count, index=ret_index)
    exposure = (open_count_series > 0).mean()
    avg_open = open_count_series.mean()
    open_end_total = sum(1 for pair in PAIRS if state[pair]["in_pos"])
    open_end_both = sum(1 for pair in PAIRS if state[pair]["in_pos"] and state[pair]["bucket"] == "Both")
    open_end_lsq = sum(1 for pair in PAIRS if state[pair]["in_pos"] and state[pair]["bucket"] == "LSQ_Only")

    rows = []
    for label, series in data.items():
        metrics = compute_metrics(series, ret_index)
        rows.append({
            "timeframe": tf_label,
            "series": label,
            "exposure_pct": exposure,
            "avg_open_positions": avg_open,
            "entries_total": entry_counts["Total"],
            "entries_both": entry_counts["Both"],
            "entries_lsq": entry_counts["LSQ_Only"],
            "exits_total": exit_counts["Total"],
            "exits_both": exit_counts["Both"],
            "exits_lsq": exit_counts["LSQ_Only"],
            "open_end_total": open_end_total,
            "open_end_both": open_end_both,
            "open_end_lsq": open_end_lsq,
            **metrics,
        })

    # Save equity curve plots (gross + ew)
    os.makedirs("docs/assets/irs", exist_ok=True)
    for label, series in data.items():
        if series.empty:
            continue
        eq = (1.0 + series).cumprod() - 1.0
        plot_path = f"docs/assets/irs/irs_portfolio_mtm_{tf_label}_{label}.png"
        try:
            import matplotlib.pyplot as plt
            plt.figure(figsize=(10, 5))
            plt.plot(eq.values)
            plt.title(f"MTM Equity Curve ({tf_label}, {label})")
            plt.ylabel("Cumulative Return")
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(plot_path)
            plt.close()
        except Exception:
            pass

    return rows


def main() -> None:
    print("=== IRS Portfolio MTM Risk Report (Hybrid, Prod-Safe Filters) ===")
    if TIMEFRAMES_OVERRIDE:
        requested = [t.strip() for t in TIMEFRAMES_OVERRIDE.split(",") if t.strip()]
        timeframes = {k: v for k, v in TIMEFRAMES.items() if k in requested}
    else:
        timeframes = TIMEFRAMES

    all_rows = []
    for tf_label, tf_hours in timeframes.items():
        print(f"Running timeframe: {tf_label}")
        prices_tf = load_prices_resampled(tf_label)
        print(f"Loaded price panel: {prices_tf.index.min()} to {prices_tf.index.max()} ({len(prices_tf)} rows)")
        all_rows.extend(run_for_timeframe(tf_label, tf_hours, prices_tf))

    out_df = pd.DataFrame(all_rows)
    if TIMEFRAMES_OVERRIDE:
        suffix = "_".join([k for k in timeframes.keys()])
        out_path = f"docs/irs_portfolio_mtm_summary_{suffix}.csv"
    else:
        out_path = "docs/irs_portfolio_mtm_summary.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
