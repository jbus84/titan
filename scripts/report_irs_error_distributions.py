import os
import sys
import glob
import numpy as np
import pandas as pd
import polars as pl

sys.path.append(os.getcwd())

from src.strategy.irs_generator import IRSGenerator

TIMEFRAMES = {
    "15m": 0.25,
}
OOS_START = "2024-01-01"
MIN_GAP_BPS = 25.0
Z_WINDOW_BARS = 200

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


def summarize_series(series: pd.Series) -> dict:
    s = series.dropna()
    if s.empty:
        return {}
    return {
        "count": int(s.shape[0]),
        "mean": float(s.mean()),
        "std": float(s.std()),
        "skew": float(s.skew()),
        "kurtosis": float(s.kurtosis()),
        "p01": float(s.quantile(0.01)),
        "p05": float(s.quantile(0.05)),
        "p25": float(s.quantile(0.25)),
        "p50": float(s.quantile(0.50)),
        "p75": float(s.quantile(0.75)),
        "p95": float(s.quantile(0.95)),
        "p99": float(s.quantile(0.99)),
    }


def plot_hist(series: pd.Series, title: str, path: str, bins: int = 80) -> None:
    s = series.dropna()
    if s.empty:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 5))
    plt.hist(s.values, bins=bins, alpha=0.7)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_tail_rates(df: pd.DataFrame, title: str, path: str) -> None:
    if df.empty:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    import matplotlib.pyplot as plt
    pairs = df["pair"].tolist()
    t2 = df["pct_abs_z_ge_2"].values
    t3 = df["pct_abs_z_ge_3"].values
    x = np.arange(len(pairs))
    width = 0.4
    plt.figure(figsize=(12, 5))
    plt.bar(x - width / 2, t2, width, label="|Z|>=2")
    plt.bar(x + width / 2, t3, width, label="|Z|>=3")
    plt.xticks(x, pairs, rotation=45, ha="right")
    plt.title(title)
    plt.ylabel("% of valid bars")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main() -> None:
    prices = load_prices()
    rows = []

    for tf_label, tf_hours in TIMEFRAMES.items():
        prices_tf = resample_prices(prices, tf_label)
        prices_tf = prices_tf[prices_tf.index >= "2023-01-01"]

        gen_lsq = IRSGenerator(
            timeframe_hours=tf_hours,
            index_mode="lsq",
            loo_scope="all",
            min_gap_bps=MIN_GAP_BPS,
            z_window_bars=Z_WINDOW_BARS,
        )
        gen_usd = IRSGenerator(
            timeframe_hours=tf_hours,
            index_mode="usd_legs",
            min_gap_bps=MIN_GAP_BPS,
            z_window_bars=Z_WINDOW_BARS,
        )

        sig_lsq = gen_lsq.generate_signals(prices_tf)
        sig_usd = gen_usd.generate_signals(prices_tf)

        lsq_oos = sig_lsq[sig_lsq.index >= OOS_START]
        usd_oos = sig_usd[sig_usd.index >= OOS_START]

        for pair in PAIRS:
            z_col = f"{pair}_Z"
            g_col = f"{pair}_GAP_BPS"
            if z_col not in lsq_oos.columns or z_col not in usd_oos.columns:
                continue

            for model, df in ("lsq", lsq_oos), ("usd_legs", usd_oos):
                z = df[z_col]
                g = df[g_col]
                z_stats = summarize_series(z)
                g_stats = summarize_series(g)

                if not z_stats:
                    continue

                rows.append({
                    "timeframe": tf_label,
                    "pair": pair,
                    "model": model,
                    "metric": "z_score",
                    **z_stats,
                    "pct_abs_z_ge_2": float((z.abs() >= 2).mean() * 100),
                    "pct_abs_z_ge_3": float((z.abs() >= 3).mean() * 100),
                })
                if g_stats:
                    rows.append({
                        "timeframe": tf_label,
                        "pair": pair,
                        "model": model,
                        "metric": "gap_bps",
                        **g_stats,
                        "pct_abs_z_ge_2": np.nan,
                        "pct_abs_z_ge_3": np.nan,
                    })

        # Pooled plots
        for model, df in ("lsq", lsq_oos), ("usd_legs", usd_oos):
            z_cols = [f"{p}_Z" for p in PAIRS if f"{p}_Z" in df.columns]
            g_cols = [f"{p}_GAP_BPS" for p in PAIRS if f"{p}_GAP_BPS" in df.columns]
            z_pool = pd.concat([df[c] for c in z_cols], axis=0)
            g_pool = pd.concat([df[c] for c in g_cols], axis=0)

            plot_hist(
                z_pool,
                f"Pooled Z Distribution ({tf_label}, {model}, z_window_bars={Z_WINDOW_BARS})",
                f"docs/assets/irs/irs_dist_z_{model}_{tf_label}.png",
            )
            plot_hist(
                g_pool,
                f"Pooled GAP_BPS Distribution ({tf_label}, {model}, z_window_bars={Z_WINDOW_BARS})",
                f"docs/assets/irs/irs_dist_gap_{model}_{tf_label}.png",
            )

        # Tail rate plots per model
        for model, df in ("lsq", lsq_oos), ("usd_legs", usd_oos):
            tail_rows = []
            for pair in PAIRS:
                z_col = f"{pair}_Z"
                if z_col not in df.columns:
                    continue
                z = df[z_col].dropna()
                if z.empty:
                    continue
                tail_rows.append({
                    "pair": pair,
                    "pct_abs_z_ge_2": float((z.abs() >= 2).mean() * 100),
                    "pct_abs_z_ge_3": float((z.abs() >= 3).mean() * 100),
                })
            tail_df = pd.DataFrame(tail_rows).sort_values("pct_abs_z_ge_2", ascending=False)
            plot_tail_rates(
                tail_df,
                f"Tail Rates by Pair ({tf_label}, {model}, z_window_bars={Z_WINDOW_BARS})",
                f"docs/assets/irs/irs_tail_rates_{model}_{tf_label}.png",
            )

    out_df = pd.DataFrame(rows)
    out_path = "docs/irs_error_distribution_summary.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
