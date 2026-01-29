import os
import sys
import glob
import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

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


def fit_distributions(z: np.ndarray) -> dict:
    z = z[np.isfinite(z)]
    if z.size < 100:
        return {}

    # Student-t fit
    df_t, loc_t, scale_t = stats.t.fit(z)
    ll_t = np.sum(stats.t.logpdf(z, df_t, loc_t, scale_t))
    k_t = 3
    aic_t = 2 * k_t - 2 * ll_t
    bic_t = k_t * np.log(z.size) - 2 * ll_t
    ks_t = stats.kstest(z, "t", args=(df_t, loc_t, scale_t))

    # Normal fit
    loc_n, scale_n = stats.norm.fit(z)
    ll_n = np.sum(stats.norm.logpdf(z, loc_n, scale_n))
    k_n = 2
    aic_n = 2 * k_n - 2 * ll_n
    bic_n = k_n * np.log(z.size) - 2 * ll_n
    ks_n = stats.kstest(z, "norm", args=(loc_n, scale_n))

    return {
        "count": int(z.size),
        "t_df": float(df_t),
        "t_loc": float(loc_t),
        "t_scale": float(scale_t),
        "t_aic": float(aic_t),
        "t_bic": float(bic_t),
        "t_ks_stat": float(ks_t.statistic),
        "t_ks_p": float(ks_t.pvalue),
        "n_loc": float(loc_n),
        "n_scale": float(scale_n),
        "n_aic": float(aic_n),
        "n_bic": float(bic_n),
        "n_ks_stat": float(ks_n.statistic),
        "n_ks_p": float(ks_n.pvalue),
        "emp_pct_abs_z_ge_2": float((np.abs(z) >= 2).mean() * 100),
        "emp_pct_abs_z_ge_3": float((np.abs(z) >= 3).mean() * 100),
        "t_pct_abs_z_ge_2": float((1 - stats.t.cdf(2, df_t, loc_t, scale_t) + stats.t.cdf(-2, df_t, loc_t, scale_t)) * 100),
        "t_pct_abs_z_ge_3": float((1 - stats.t.cdf(3, df_t, loc_t, scale_t) + stats.t.cdf(-3, df_t, loc_t, scale_t)) * 100),
        "n_pct_abs_z_ge_2": float((1 - stats.norm.cdf(2, loc_n, scale_n) + stats.norm.cdf(-2, loc_n, scale_n)) * 100),
        "n_pct_abs_z_ge_3": float((1 - stats.norm.cdf(3, loc_n, scale_n) + stats.norm.cdf(-3, loc_n, scale_n)) * 100),
    }


def qq_plot(z: np.ndarray, df_t: float, loc_t: float, scale_t: float, title: str, path: str) -> None:
    z = z[np.isfinite(z)]
    if z.size < 100:
        return
    z_sorted = np.sort(z)
    probs = (np.arange(1, z_sorted.size + 1) - 0.5) / z_sorted.size
    t_quant = stats.t.ppf(probs, df_t, loc_t, scale_t)
    n_quant = stats.norm.ppf(probs, np.mean(z), np.std(z, ddof=1))

    os.makedirs(os.path.dirname(path), exist_ok=True)
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6, 6))
    plt.scatter(t_quant, z_sorted, s=6, alpha=0.5, label="Student-t")
    plt.scatter(n_quant, z_sorted, s=6, alpha=0.3, label="Normal")
    lim = max(np.max(np.abs(t_quant)), np.max(np.abs(z_sorted)))
    plt.plot([-lim, lim], [-lim, lim], color="black", lw=1)
    plt.title(title)
    plt.xlabel("Theoretical Quantiles")
    plt.ylabel("Empirical Quantiles")
    plt.legend()
    plt.grid(True, alpha=0.3)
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

        # Pair-level fits
        for pair in PAIRS:
            z_col = f"{pair}_Z"
            if z_col not in lsq_oos.columns or z_col not in usd_oos.columns:
                continue
            for model, df in ("lsq", lsq_oos), ("usd_legs", usd_oos):
                z = df[z_col].dropna().to_numpy()
                stats_row = fit_distributions(z)
                if not stats_row:
                    continue
                rows.append({
                    "timeframe": tf_label,
                    "model": model,
                    "pair": pair,
                    "scope": "pair",
                    **stats_row,
                })

        # Pooled fits per model
        for model, df in ("lsq", lsq_oos), ("usd_legs", usd_oos):
            z_cols = [f"{p}_Z" for p in PAIRS if f"{p}_Z" in df.columns]
            z_pool = pd.concat([df[c] for c in z_cols], axis=0).dropna().to_numpy()
            stats_row = fit_distributions(z_pool)
            if not stats_row:
                continue
            rows.append({
                "timeframe": tf_label,
                "model": model,
                "pair": "ALL",
                "scope": "pooled",
                **stats_row,
            })
            qq_plot(
                z_pool,
                stats_row["t_df"],
                stats_row["t_loc"],
                stats_row["t_scale"],
                f"QQ Plot ({tf_label}, {model}, z_window_bars={Z_WINDOW_BARS})",
                f"docs/assets/irs/irs_qq_{model}_{tf_label}.png",
            )

    out_df = pd.DataFrame(rows)
    out_path = "docs/irs_t_fit_summary.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
