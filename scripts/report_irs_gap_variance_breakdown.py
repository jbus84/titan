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


def main() -> None:
    prices = load_prices()
    rows = []

    for tf_label, tf_hours in TIMEFRAMES.items():
        prices_tf = resample_prices(prices, tf_label)
        prices_tf = prices_tf[prices_tf.index >= "2023-01-01"]

        for model in ["lsq", "usd_legs"]:
            gen = IRSGenerator(
                timeframe_hours=tf_hours,
                index_mode=model,
                loo_scope="all" if model == "lsq" else "none",
                min_gap_bps=MIN_GAP_BPS,
                z_window_bars=Z_WINDOW_BARS,
            )
            sigs = gen.generate_signals(prices_tf)
            sigs_oos = sigs[sigs.index >= OOS_START]

            for pair in PAIRS:
                z_col = f"{pair}_Z"
                g_col = f"{pair}_GAP_BPS"
                if z_col not in sigs_oos.columns or g_col not in sigs_oos.columns:
                    continue

                z = sigs_oos[z_col]
                g = sigs_oos[g_col]
                p = prices_tf.loc[sigs_oos.index, pair] if pair in prices_tf.columns else None
                if p is None:
                    continue

                # reconstruct theory price from gap: gap = log(market) - log(theory)
                # so log(theory) = log(market) - gap
                log_market = np.log(p)
                log_theory = log_market - (g / 10000.0)

                df = pd.DataFrame({
                    "log_market": log_market,
                    "log_theory": log_theory,
                    "gap": g / 10000.0,
                    "z": z,
                }).dropna()

                if df.empty:
                    continue

                var_market = df["log_market"].var()
                var_theory = df["log_theory"].var()
                cov = df["log_market"].cov(df["log_theory"])
                var_gap = df["gap"].var()
                std_z = df["z"].std()
                corr = df["log_market"].corr(df["log_theory"])

                # implied gap variance from market/theory components
                var_gap_implied = var_market + var_theory - 2.0 * cov

                rows.append({
                    "timeframe": tf_label,
                    "model": model,
                    "pair": pair,
                    "count": int(df.shape[0]),
                    "var_log_market": float(var_market),
                    "var_log_theory": float(var_theory),
                    "cov_market_theory": float(cov),
                    "corr_market_theory": float(corr),
                    "var_gap": float(var_gap),
                    "var_gap_implied": float(var_gap_implied),
                    "std_gap": float(np.sqrt(var_gap)),
                    "std_gap_implied": float(np.sqrt(var_gap_implied)) if var_gap_implied >= 0 else np.nan,
                    "std_z": float(std_z),
                })

    out_df = pd.DataFrame(rows)
    out_path = "docs/irs_gap_variance_breakdown.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
