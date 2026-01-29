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
MIN_GAP_BPS = 25.0
SPREAD_BPS = 1.0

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
                direction = np.sign(m) if mode == "trend" else -np.sign(m)
                entry_price = p
        else:
            exit_cond = False
            duration = i - entry_idx
            exit_reason = None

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
                    "entry_time": zs.index[entry_idx],
                    "exit_time": zs.index[i],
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
    win_mask = df["net_bps"] > 0
    avg_win = df.loc[win_mask, "net_bps"].mean() if win_mask.any() else 0.0
    avg_loss = df.loc[~win_mask, "net_bps"].mean() if (~win_mask).any() else 0.0
    profit_factor = df.loc[win_mask, "net_bps"].sum() / abs(df.loc[~win_mask, "net_bps"].sum()) if (~win_mask).any() else np.nan
    reasons = df["exit_reason"].value_counts(normalize=True).to_dict()

    # Equity curve by exit time for drawdown and Sharpe
    eq = df.sort_values("exit_time")["net_bps"].cumsum()
    dd = (eq - eq.cummax()).min() if not eq.empty else 0.0
    returns = df["net_bps"]
    sharpe = np.nan
    if returns.std() > 0:
        sharpe = (returns.mean() / returns.std()) * np.sqrt(len(returns))

    return {
        "n": n,
        "acc": wins / n if n else 0.0,
        "net_bps": df["net_bps"].sum(),
        "avg_bps": df["net_bps"].mean(),
        "avg_dur": df["duration"].mean(),
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "profit_factor": profit_factor,
        "max_drawdown": dd,
        "sharpe": sharpe,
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

    trend_max_hold_bars = max(1, int(TREND_MAX_HOLD_HOURS / tf_hours))
    mean_max_hold_bars = max(1, int(MEAN_MAX_HOLD_HOURS / tf_hours))

    rows = []
    all_trades = []

    for pair in PAIRS:
        if pair not in prices_oos.columns:
            continue
        zl = lsq_oos[f"{pair}_Z"]
        zu = usd_oos[f"{pair}_Z"]
        p = prices_oos[pair]

        both_mask = (zl.abs() >= Z_THRESHOLD) & (zu.abs() >= Z_THRESHOLD) & (np.sign(zl) == np.sign(zu))
        conflict_mask = (zl.abs() >= Z_THRESHOLD) & (zu.abs() >= Z_THRESHOLD) & (np.sign(zl) != np.sign(zu))
        lsq_only_mask = (zl.abs() >= Z_THRESHOLD) & (~both_mask) & (~conflict_mask)

        both_trades = simulate_trades(
            p,
            zl.where(both_mask),
            zl,
            exit_z=TREND_EXIT_Z,
            max_hold_bars=trend_max_hold_bars,
            mode="trend",
            no_entry_mask=no_entry_mask,
            force_exit_mask=force_exit_mask,
        )
        for t in both_trades:
            t["class"] = "Both"
            t["pair"] = pair
        all_trades.extend(both_trades)

        lsq_trades = simulate_trades(
            p,
            zl.where(lsq_only_mask),
            zl,
            exit_z=MEAN_EXIT_Z,
            max_hold_bars=mean_max_hold_bars,
            mode="mean",
            no_entry_mask=no_entry_mask,
            force_exit_mask=force_exit_mask,
        )
        for t in lsq_trades:
            t["class"] = "LSQ_Only"
            t["pair"] = pair
        all_trades.extend(lsq_trades)

    # Summaries by class and overall
    trade_df = pd.DataFrame(all_trades)
    for cls in ["Both", "LSQ_Only"]:
        stats = summarize_trades(trade_df[trade_df["class"] == cls].to_dict("records"))
        rows.append({
            "timeframe": tf_label,
            "class": cls,
            **stats,
        })

    stats_all = summarize_trades(trade_df.to_dict("records"))
    rows.append({
        "timeframe": tf_label,
        "class": "Hybrid_Total",
        **stats_all,
    })

    # Save equity curve plot
    if not trade_df.empty:
        eq = trade_df.sort_values("exit_time")["net_bps"].cumsum()
        os.makedirs("docs/assets/irs", exist_ok=True)
        plot_path = f"docs/assets/irs/irs_hybrid_equity_{tf_label}.png"
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 5))
        plt.plot(eq.values)
        plt.title(f"Hybrid Equity Curve ({tf_label})")
        plt.ylabel("Cumulative Net BPS")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(plot_path)

    return rows


def main() -> None:
    print("=== IRS Hybrid Portfolio Backtest (Prod-Safe Filters) ===")
    prices = load_prices()
    print(f"Loaded price panel: {prices.index.min()} to {prices.index.max()} ({len(prices)} rows)")

    all_rows = []
    for tf_label, tf_hours in TIMEFRAMES.items():
        print(f"Running timeframe: {tf_label}")
        all_rows.extend(run_for_timeframe(tf_label, tf_hours, prices))

    out_df = pd.DataFrame(all_rows)
    out_path = "docs/irs_hybrid_portfolio_summary.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
