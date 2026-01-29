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
MIN_STD_LOG = 1e-9
MIN_STD_BPS = MIN_STD_LOG * 10000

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


def rolling_robust_z(gap_bps: pd.Series) -> pd.Series:
    window = Z_WINDOW_BARS
    minp = max(1, window // 4)
    median = gap_bps.rolling(window=window, min_periods=minp).median()
    q75 = gap_bps.rolling(window=window, min_periods=minp).quantile(0.75)
    q25 = gap_bps.rolling(window=window, min_periods=minp).quantile(0.25)
    iqr = q75 - q25
    robust_std = iqr / 1.349
    robust_std = robust_std.mask(robust_std.abs() < MIN_STD_BPS)
    return (gap_bps - median) / robust_std


def tail_rates(z: pd.Series) -> dict:
    z = z.dropna()
    if z.empty:
        return {"pct_abs_z_ge_2": np.nan, "pct_abs_z_ge_3": np.nan, "count": 0}
    return {
        "pct_abs_z_ge_2": float((z.abs() >= 2).mean() * 100),
        "pct_abs_z_ge_3": float((z.abs() >= 3).mean() * 100),
        "count": int(z.shape[0]),
    }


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

        for model, df in ("lsq", lsq_oos), ("usd_legs", usd_oos):
            z_cols = [f"{p}_Z" for p in PAIRS if f"{p}_Z" in df.columns]
            if not z_cols:
                continue
            pooled = pd.concat([df[c] for c in z_cols], axis=0).dropna()
            scale = float(pooled.std()) if not pooled.empty else np.nan

            # Pooled scale stats
            if not np.isnan(scale) and scale > 0:
                pooled_scaled = pooled / scale
                pooled_raw = tail_rates(pooled)
                pooled_scaled_rates = tail_rates(pooled_scaled)
                rows.append({
                    "timeframe": tf_label,
                    "model": model,
                    "pair": "ALL",
                    "method": "raw",
                    **pooled_raw,
                    "scale": scale,
                })
                rows.append({
                    "timeframe": tf_label,
                    "model": model,
                    "pair": "ALL",
                    "method": "scaled_global",
                    **pooled_scaled_rates,
                    "scale": scale,
                })

            for pair in PAIRS:
                z_col = f"{pair}_Z"
                g_col = f"{pair}_GAP_BPS"
                if z_col not in df.columns or g_col not in df.columns:
                    continue
                z = df[z_col]
                g = df[g_col]

                raw = tail_rates(z)
                rows.append({
                    "timeframe": tf_label,
                    "model": model,
                    "pair": pair,
                    "method": "raw",
                    **raw,
                    "scale": scale,
                })

                if not np.isnan(scale) and scale > 0:
                    scaled = tail_rates(z / scale)
                    rows.append({
                        "timeframe": tf_label,
                        "model": model,
                        "pair": pair,
                        "method": "scaled_global",
                        **scaled,
                        "scale": scale,
                    })

                robust_z = rolling_robust_z(g)
                robust = tail_rates(robust_z)
                rows.append({
                    "timeframe": tf_label,
                    "model": model,
                    "pair": pair,
                    "method": "robust_iqr",
                    **robust,
                    "scale": scale,
                })

    out_df = pd.DataFrame(rows)
    out_path = "docs/irs_z_scaling_comparison.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
