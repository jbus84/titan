import os
import sys
import numpy as np
import pandas as pd
import polars as pl
import matplotlib.pyplot as plt

# Add project root
sys.path.append(os.getcwd())

from src.forge.train import TitanTrainer
from src.strategy.irs_generator import IRSGenerator

IRS_MAX_FFILL_BARS = 4
TIMEFRAME = "1h"
PAIRS = ["EURUSD", "GBPUSD"]
PLOT_TAIL_BARS = 1500


def _get_price_col(df: pl.DataFrame) -> str:
    for col in ("mid_close", "close"):
        if col in df.columns:
            return col
    raise ValueError("No price column found (expected mid_close or close).")


def _rolling_z(series: pd.Series, window: int) -> pd.Series:
    mean = series.rolling(window=window).mean()
    std = series.rolling(window=window).std()
    return (series - mean) / std


def audit_rule_based():
    print("=== IRS Rule-Based Audit: USD-Leg vs LSQ+LOO ===")

    trainer = TitanTrainer()
    df = trainer.load_data()

    price_col = _get_price_col(df)

    df_pivoted = df.select(["timestamp", "pair", price_col])
    df_res = df_pivoted.group_by_dynamic("timestamp", every=TIMEFRAME, group_by="pair").agg(
        pl.col(price_col).last()
    )
    pdf = df_res.pivot(index="timestamp", on="pair", values=price_col).to_pandas()
    prices_df = pdf.set_index("timestamp").sort_index()

    if IRS_MAX_FFILL_BARS is not None:
        prices_df = prices_df.ffill(limit=IRS_MAX_FFILL_BARS)
    else:
        prices_df = prices_df.ffill()

    gen_base = IRSGenerator(
        timeframe_hours=1.0,
        index_mode="usd_legs",
        loo_scope="none",
        min_gap_bps=0.0,
    )
    gen_loo = IRSGenerator(
        timeframe_hours=1.0,
        index_mode="lsq",
        loo_scope="usd_only",
        min_gap_bps=25.0,
    )

    sig_base = gen_base.generate_signals(prices_df)
    sig_loo = gen_loo.generate_signals(prices_df)

    os.makedirs("docs/assets/irs", exist_ok=True)

    for pair in PAIRS:
        if pair not in prices_df.columns:
            print(f"Skipping {pair}: not in dataset")
            continue

        z_base = sig_base.get(f"{pair}_Z")
        z_loo = sig_loo.get(f"{pair}_Z")
        if z_base is None or z_loo is None:
            print(f"Skipping {pair}: IRS signals not available")
            continue

        price = prices_df[pair]
        market_z = _rolling_z(np.log(price), window=gen_loo.z_window)

        corr_base = z_base.corr(market_z)
        corr_loo = z_loo.corr(market_z)
        corr_between = z_base.corr(z_loo)

        sig_base_count = (sig_base[f"{pair}_SIGNAL"] != 0).sum()
        sig_loo_count = (sig_loo[f"{pair}_SIGNAL"] != 0).sum()

        print(f"\n{pair}:")
        print(f"  Corr(IRS_base, Market_Z): {corr_base:.4f}")
        print(f"  Corr(IRS_loo,  Market_Z): {corr_loo:.4f}")
        print(f"  Corr(IRS_base, IRS_loo): {corr_between:.4f}")
        print(f"  Signal Count (Base): {sig_base_count}")
        print(f"  Signal Count (LOO+GapFloor): {sig_loo_count}")

        tail_slice = slice(-PLOT_TAIL_BARS, None)
        fig, axes = plt.subplots(2, 1, figsize=(12, 7))

        axes[0].plot(z_base[tail_slice], label="IRS Z (USD-leg)", alpha=0.8)
        axes[0].plot(z_loo[tail_slice], label="IRS Z (LSQ+LOO)", alpha=0.8)
        axes[0].plot(market_z[tail_slice], label="Market Z", alpha=0.5, linestyle="--")
        axes[0].axhline(2.0, color="black", linewidth=0.8, linestyle=":")
        axes[0].axhline(-2.0, color="black", linewidth=0.8, linestyle=":")
        axes[0].set_title(
            f"{pair} IRS Comparison | Corr base/market={corr_base:.2f} | corr loo/market={corr_loo:.2f}"
        )
        axes[0].legend(loc="upper right")
        axes[0].grid(True, alpha=0.3)

        axes[1].bar([0, 1], [sig_base_count, sig_loo_count], color=["#4C78A8", "#F58518"])
        axes[1].set_xticks([0, 1])
        axes[1].set_xticklabels(["Base", "LSQ+LOO"])
        axes[1].set_ylabel("Signal Count")
        axes[1].set_title("Signal Frequency (Full Sample)")
        axes[1].grid(True, axis="y", alpha=0.3)

        out_path = f"docs/assets/irs/irs_rule_based_{pair.lower()}.png"
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
        print(f"  Plot saved: {out_path}")


if __name__ == "__main__":
    audit_rule_based()
