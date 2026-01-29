import os
import sys
import glob
import numpy as np
import pandas as pd
import polars as pl
import matplotlib.pyplot as plt

# Add project root
sys.path.append(os.getcwd())

from src.strategy.irs_generator import IRSGenerator

START_DATE = "2018-01-01"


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
    pdf = full_df.sort("timestamp").to_pandas().set_index("timestamp")
    pdf = pdf[pdf.index >= START_DATE]
    return pdf


def main() -> None:
    print("=== IRS Coverage Report ===")
    prices = load_prices()
    print(f"Dataset range: {prices.index.min()} to {prices.index.max()} ({len(prices)} bars)")

    gen = IRSGenerator()
    parsed_pairs = [p for p in prices.columns if gen._parse_pair(p)]
    if not parsed_pairs:
        raise RuntimeError("No parseable IRS pairs found in dataset")

    coverage = prices[parsed_pairs].notna().mean().sort_values(ascending=True)

    required_pairs = [p for p in gen.pair_map.keys() if p in prices.columns]
    common_mask = prices[required_pairs].notna().all(axis=1)
    common_cov = float(common_mask.mean())

    eq_counts = prices[parsed_pairs].notna().sum(axis=1)

    # Save summary CSV
    summary_path = "docs/irs_coverage_summary.csv"
    cov_df = pd.DataFrame({"pair": coverage.index, "coverage": coverage.values})
    cov_df.to_csv(summary_path, index=False)
    print(f"Pair coverage saved: {summary_path}")

    # Plot per-pair coverage
    os.makedirs("docs/assets/irs", exist_ok=True)
    plt.figure(figsize=(12, 6))
    plt.bar(coverage.index, coverage.values)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Coverage (non-null %) ")
    plt.title("IRS Pair Coverage (features_ohlc_realistic)")
    plt.tight_layout()
    out_pairs = "docs/assets/irs/irs_coverage_pairs.png"
    plt.savefig(out_pairs)
    print(f"Plot saved: {out_pairs}")

    # Plot equation count histogram
    plt.figure(figsize=(10, 6))
    plt.hist(eq_counts, bins=30, alpha=0.8, edgecolor="black")
    plt.title("IRS Equation Count per Bar (Non-null Pairs)")
    plt.xlabel("Non-null pair count")
    plt.ylabel("Frequency")
    plt.grid(True, alpha=0.3)
    out_eq = "docs/assets/irs/irs_coverage_equation_count.png"
    plt.savefig(out_eq)
    print(f"Plot saved: {out_eq}")

    print(f"Strict intersection coverage (pair_map inputs): {common_cov:.1%}")


if __name__ == "__main__":
    main()
