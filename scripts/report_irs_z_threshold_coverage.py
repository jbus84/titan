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
    "1h": 1.0,
    "4h": 4.0,
}
OOS_START = "2024-01-01"
Z_THRESHOLD = 2.0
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
            col = f"{pair}_Z"
            if col not in lsq_oos.columns or col not in usd_oos.columns:
                continue
            zl = lsq_oos[col]
            zu = usd_oos[col]

            lsq_valid = int(zl.notna().sum())
            usd_valid = int(zu.notna().sum())
            lsq_hit = int((zl.abs() >= Z_THRESHOLD).sum())
            usd_hit = int((zu.abs() >= Z_THRESHOLD).sum())

            both_valid_mask = zl.notna() & zu.notna()
            both_valid = int(both_valid_mask.sum())
            both_hit = int(((zl.abs() >= Z_THRESHOLD) & (zu.abs() >= Z_THRESHOLD) & both_valid_mask).sum())

            rows.append({
                "timeframe": tf_label,
                "pair": pair,
                "lsq_valid": lsq_valid,
                "lsq_pct_z>=2": (lsq_hit / lsq_valid) * 100 if lsq_valid else 0.0,
                "usd_valid": usd_valid,
                "usd_pct_z>=2": (usd_hit / usd_valid) * 100 if usd_valid else 0.0,
                "both_valid": both_valid,
                "both_pct_z>=2": (both_hit / both_valid) * 100 if both_valid else 0.0,
            })

    out_df = pd.DataFrame(rows)
    out_path = "docs/irs_z_threshold_coverage.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
