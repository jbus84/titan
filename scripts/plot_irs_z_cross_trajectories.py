import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(os.getcwd())

from src.strategy.irs_generator import IRSGenerator

TF_LABEL = os.getenv("IRS_TF_LABEL", "5m")
TF_HOURS_MAP = {
    "5m": 1.0 / 12.0,
    "15m": 0.25,
    "1h": 1.0,
    "4h": 4.0,
}
TF_HOURS = TF_HOURS_MAP.get(TF_LABEL, 1.0 / 12.0)

RESAMPLE_CACHE = os.getenv(
    "IRS_RESAMPLE_CACHE",
    f"data/ml/features_ohlc_realistic_resampled/prices_{TF_LABEL}.parquet",
)
OUT_PATH = os.getenv(
    "IRS_OUT_PATH",
    f"docs/assets/irs_z_cross_trajectories_{TF_LABEL}.png",
)

Z_THRESHOLD = float(os.getenv("IRS_Z_THRESHOLD", "2.0"))
MAX_HOURS = float(os.getenv("IRS_MAX_HOURS", "6"))
MAX_EVENTS = int(os.getenv("IRS_MAX_EVENTS", "0"))
RANDOM_SEED = int(os.getenv("IRS_RANDOM_SEED", "42"))
LOG_BPS_SCALE = os.getenv("IRS_LOG_BPS", "1").strip() not in ("0", "false", "False")
LOG_LINTHRESH = float(os.getenv("IRS_BPS_LINTHRESH", "10.0"))
LINE_ALPHA = float(os.getenv("IRS_LINE_ALPHA", "0.03"))
Y_LIMIT_BPS = float(os.getenv("IRS_Y_LIMIT_BPS", "0"))
DEVIATION_MODE = os.getenv("IRS_DEVIATION_MODE", "z").strip().lower()
KALMAN_Q_SCALE = float(os.getenv("IRS_KALMAN_Q_SCALE", "0.1"))
KALMAN_R_SCALE = float(os.getenv("IRS_KALMAN_R_SCALE", "1.0"))
TAIL_PCT = float(os.getenv("IRS_TAIL_PCT", "0"))
EVENT_MODE = os.getenv("IRS_EVENT_MODE", "cross").strip().lower()

Z_WINDOW_BARS = int(os.getenv("IRS_Z_WINDOW_BARS", "200"))
MIN_GAP_BPS = float(os.getenv("IRS_MIN_GAP_BPS", "25.0"))

OOS_START = os.getenv("IRS_START", "2024-01-01")

PAIRS = [
    "EURUSD", "GBPUSD", "USDJPY", "USDCAD", "AUDUSD", "NZDUSD", "USDCHF",
    "EURGBP", "EURJPY", "EURCHF", "EURCAD", "EURAUD", "EURNZD",
    "GBPJPY", "GBPCHF", "GBPCAD", "GBPAUD", "GBPNZD",
    "AUDJPY", "AUDCHF", "AUDCAD", "AUDNZD",
    "NZDJPY", "NZDCHF", "NZDCAD",
    "CADJPY", "CADCHF",
    "CHFJPY",
    "XAUUSD", "XAGUSD", "XBRUSD",
]

EXCLUDE_PAIRS = set(
    p.strip()
    for p in os.getenv("IRS_EXCLUDE_PAIRS", "XAUUSD,XAGUSD,XBRUSD").split(",")
    if p.strip()
)

LSQ_INPUTS = os.getenv("IRS_LSQ_INPUTS", "all").strip().lower()


def _load_prices() -> pd.DataFrame:
    if not os.path.exists(RESAMPLE_CACHE):
        raise RuntimeError(f"Missing cache: {RESAMPLE_CACHE}")
    prices = pd.read_parquet(RESAMPLE_CACHE)
    prices["timestamp"] = pd.to_datetime(prices["timestamp"])
    prices = prices.set_index("timestamp").sort_index()
    return prices


def _select_pairs(prices: pd.DataFrame) -> List[str]:
    return [p for p in PAIRS if p in prices.columns and p not in EXCLUDE_PAIRS]


def _compute_z(prices: pd.DataFrame) -> pd.DataFrame:
    gen = IRSGenerator(
        timeframe_hours=TF_HOURS,
        index_mode="lsq",
        loo_scope="all",
        min_gap_bps=MIN_GAP_BPS,
        z_window_bars=Z_WINDOW_BARS,
    )
    return gen.generate_signals(prices)


def _kalman_innovations(series: pd.Series) -> pd.Series:
    values = series.to_numpy(dtype=float)
    mask = np.isfinite(values)
    if mask.sum() < 5:
        return pd.Series(np.full_like(values, np.nan), index=series.index)
    var_y = float(np.nanvar(values))
    if not np.isfinite(var_y) or var_y <= 0:
        return pd.Series(np.full_like(values, np.nan), index=series.index)
    diffs = np.diff(values[mask])
    var_d = float(np.nanvar(diffs)) if diffs.size else var_y
    q = max(var_d * KALMAN_Q_SCALE, 1e-12)
    r = max(var_y * KALMAN_R_SCALE, 1e-12)

    innovations = np.full_like(values, np.nan)
    x = values[mask][0]
    P = r
    for i, y in enumerate(values):
        # predict
        x_pred = x
        P_pred = P + q
        if not np.isfinite(y):
            x = x_pred
            P = P_pred
            continue
        innov = y - x_pred
        S = P_pred + r
        if S <= 0 or not np.isfinite(S):
            continue
        K = P_pred / S
        x = x_pred + K * innov
        P = (1 - K) * P_pred
        innovations[i] = innov / np.sqrt(S)
    return pd.Series(innovations, index=series.index)


def _compute_kalman_deviation(prices: pd.DataFrame) -> Dict[str, pd.Series]:
    gen = IRSGenerator(
        timeframe_hours=TF_HOURS,
        index_mode="lsq",
        loo_scope="all",
        min_gap_bps=0.0,
        z_window_bars=Z_WINDOW_BARS,
    )
    indices = gen.compute_indices(prices)
    deviations: Dict[str, pd.Series] = {}
    for pair in prices.columns:
        parsed = gen._parse_pair(pair)
        if not parsed:
            continue
        base, quote = parsed
        base_col = f"{base}_INDEX"
        quote_col = f"{quote}_INDEX"
        if base_col not in indices.columns or quote_col not in indices.columns:
            continue
        theory = indices[base_col] / indices[quote_col]
        gap = np.log(prices[pair]) - np.log(theory)
        deviations[pair] = _kalman_innovations(gap)
    return deviations

def _extract_trajectories(
    prices: pd.Series,
    z: pd.Series,
    horizon_bars: int,
    threshold: float,
    event_mode: str,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    highs = []
    lows = []
    z_vals = z.to_numpy()
    price_vals = prices.to_numpy()

    for i in range(1, len(z_vals) - horizon_bars):
        z_prev = z_vals[i - 1]
        z_cur = z_vals[i]
        if np.isnan(z_prev) or np.isnan(z_cur):
            continue
        if np.isnan(price_vals[i]):
            continue
        window = price_vals[i : i + horizon_bars + 1]
        if np.isnan(window).any():
            continue
        ret_bps = (window / window[0] - 1.0) * 10000.0
        if event_mode == "exceed":
            if z_cur > threshold:
                highs.append(ret_bps)
            elif z_cur < -threshold:
                lows.append(ret_bps)
        else:
            if z_prev <= threshold and z_cur > threshold:
                highs.append(ret_bps)
            elif z_prev >= -threshold and z_cur < -threshold:
                lows.append(ret_bps)

    return highs, lows


def _sample_events(events: List[np.ndarray], max_events: int, rng: np.random.Generator) -> List[np.ndarray]:
    if max_events <= 0:
        return events
    if len(events) <= max_events:
        return events
    idx = rng.choice(len(events), size=max_events, replace=False)
    return [events[i] for i in idx]


def main() -> None:
    prices = _load_prices()
    if OOS_START:
        prices = prices[prices.index >= OOS_START]

    plot_pairs = _select_pairs(prices)
    if not plot_pairs:
        raise RuntimeError("No configured pairs found in cache")

    if LSQ_INPUTS == "fx_only":
        lsq_prices = prices[plot_pairs]
    else:
        lsq_prices = prices

    sigs = None
    deviations = None
    if DEVIATION_MODE == "kalman":
        deviations = _compute_kalman_deviation(lsq_prices)
    else:
        sigs = _compute_z(lsq_prices)

    horizon_bars = max(1, int(MAX_HOURS / TF_HOURS))
    all_highs: List[np.ndarray] = []
    all_lows: List[np.ndarray] = []

    def series_threshold(series: pd.Series) -> float | None:
        if TAIL_PCT <= 0:
            return Z_THRESHOLD
        values = series.to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            return None
        q = 1.0 - (TAIL_PCT / 100.0)
        return float(np.quantile(np.abs(values), q))

    for pair in plot_pairs:

        if DEVIATION_MODE == "kalman":
            series = deviations.get(pair) if deviations else None
            if series is None:
                continue
            threshold = series_threshold(series)
            if threshold is None:
                continue
            highs, lows = _extract_trajectories(
                prices[pair],
                series,
                horizon_bars,
                threshold,
                EVENT_MODE,
            )
        else:
            z_col = f"{pair}_Z"
            if z_col not in sigs.columns:
                continue
            series = sigs[z_col]
            threshold = series_threshold(series)
            if threshold is None:
                continue
            highs, lows = _extract_trajectories(
                prices[pair],
                series,
                horizon_bars,
                threshold,
                EVENT_MODE,
            )
        all_highs.extend(highs)
        all_lows.extend(lows)

    rng = np.random.default_rng(RANDOM_SEED)
    all_highs = _sample_events(all_highs, MAX_EVENTS, rng)
    all_lows = _sample_events(all_lows, MAX_EVENTS, rng)

    x = np.arange(horizon_bars + 1) * TF_HOURS
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    label = "Kalman innovation" if DEVIATION_MODE == "kalman" else "Z"
    threshold_label = f"±{Z_THRESHOLD:g}"
    if TAIL_PCT > 0:
        label = f"{label} (top {TAIL_PCT:.0f}% tail)"
        threshold_label = f"top {TAIL_PCT:.0f}% tail"
    event_label = "exceedance" if EVENT_MODE == "exceed" else "cross"
    fig.suptitle(
        f"{TF_LABEL} {label} {event_label.capitalize()} Trajectories ({threshold_label}, {MAX_HOURS:.0f}h window)\n"
        f"pairs={len(plot_pairs)}, highs={len(all_highs)}, lows={len(all_lows)}",
        fontsize=12,
    )

    for ax, data, title in [
        (axes[0], all_highs, f"High {event_label} ({label} > +thr)"),
        (axes[1], all_lows, f"Low {event_label} ({label} < -thr)"),
    ]:
        if LOG_BPS_SCALE:
            ax.set_yscale("symlog", linthresh=LOG_LINTHRESH)
        if Y_LIMIT_BPS and Y_LIMIT_BPS > 0:
            ax.set_ylim(-Y_LIMIT_BPS, Y_LIMIT_BPS)
        for series in data:
            ax.plot(x, series, color="tab:blue", alpha=LINE_ALPHA, linewidth=0.8)
        if data:
            stacked = np.vstack(data)
            median = np.median(stacked, axis=0)
            mean = np.mean(stacked, axis=0)
            ax.plot(x, median, color="black", linewidth=1.5, label="median")
            ax.plot(x, mean, color="#ff66b3", linewidth=1.2, linestyle=":", label="mean")
        ax.axhline(0.0, color="gray", linewidth=1.0, linestyle="--")
        ax.set_title(title)
        ax.set_xlabel("Hours after cross")
        ax.grid(True, alpha=0.2)

    axes[0].set_ylabel("Cumulative return (bps)")
    axes[0].legend(loc="upper left", frameon=False)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=150)
    print(f"Saved plot: {OUT_PATH}")


if __name__ == "__main__":
    main()
