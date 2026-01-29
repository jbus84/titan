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

TIMEFRAME = "1h"
FFILL_LIMIT = 4
HORIZON_BARS = 12  # 12h forward return
LOO_SCOPE = "usd_only"  # all or usd_only
START_YEAR = 2022
STRIDE = 2  # downsample rows to speed up LSQ
PAIRS = [
    "EURUSD", "GBPUSD", "USDJPY", "USDCAD", "AUDUSD", "NZDUSD", "USDCHF",
    "XAUUSD", "XAGUSD", "XBRUSD",
]
TOP_PCTS = [0.01, 0.05]
PLOT_PAIR = "EURUSD"


def _get_price_col(df: pl.DataFrame) -> str:
    for col in ("mid_close", "close"):
        if col in df.columns:
            return col
    raise ValueError("No price column found (expected mid_close or close).")


def _forward_log_return(series: pd.Series, horizon: int) -> pd.Series:
    return np.log(series).diff(horizon).shift(-horizon)


def _directional_accuracy(z: pd.Series, fwd_ret: pd.Series) -> float:
    pred = -np.sign(z)
    valid = pred != 0
    pred = pred[valid]
    ret = fwd_ret[valid]
    return float((pred * ret > 0).mean()) if len(ret) else np.nan


def _mean_signed_return(z: pd.Series, fwd_ret: pd.Series) -> float:
    pred = -np.sign(z)
    valid = pred != 0
    pred = pred[valid]
    ret = fwd_ret[valid]
    return float((pred * ret).mean()) if len(ret) else np.nan


def audit_residual_alpha():
    print("=== IRS Residual Alpha Audit: LSQ vs USD-leg ===")

    trainer = TitanTrainer()
    df = trainer.load_data()

    price_col = _get_price_col(df)

    if START_YEAR is not None:
        df = df.filter(pl.col("timestamp").dt.year() >= START_YEAR)

    df_pivoted = df.select(["timestamp", "pair", price_col])
    df_res = df_pivoted.group_by_dynamic("timestamp", every=TIMEFRAME, group_by="pair").agg(
        pl.col(price_col).last()
    )
    pdf = df_res.pivot(index="timestamp", on="pair", values=price_col).to_pandas()
    prices_df = pdf.set_index("timestamp").sort_index()
    if FFILL_LIMIT is not None:
        prices_df = prices_df.ffill(limit=FFILL_LIMIT)

    if STRIDE and STRIDE > 1:
        prices_df = prices_df.iloc[::STRIDE].copy()

    pairs = [p for p in PAIRS if p in prices_df.columns]
    if not pairs:
        print("No target pairs available in dataset.")
        return

    gen_usd = IRSGenerator(timeframe_hours=1.0, index_mode="usd_legs", loo_scope="none", min_gap_bps=0.0)
    gen_lsq = IRSGenerator(timeframe_hours=1.0, index_mode="lsq", loo_scope=LOO_SCOPE, min_gap_bps=0.0)

    sig_usd = gen_usd.generate_signals(prices_df)
    sig_lsq = gen_lsq.generate_signals(prices_df)

    summaries = []
    all_rows = []

    for pair in pairs:
        z_u = sig_usd.get(f"{pair}_Z")
        z_l = sig_lsq.get(f"{pair}_Z")
        if z_u is None or z_l is None:
            continue

        price = prices_df[pair]
        fwd = _forward_log_return(price, HORIZON_BARS)

        df_pair = pd.DataFrame({
            "z_usd": z_u,
            "z_lsq": z_l,
            "fwd": fwd,
        }).dropna()

        if df_pair.empty:
            continue

        df_pair["delta"] = df_pair["z_lsq"] - df_pair["z_usd"]

        corr = df_pair["z_usd"].corr(df_pair["z_lsq"])
        disagree = (np.sign(df_pair["z_usd"]) != np.sign(df_pair["z_lsq"]))
        disagree_rate = float(disagree.mean())

        acc_usd = _directional_accuracy(df_pair["z_usd"], df_pair["fwd"])
        acc_lsq = _directional_accuracy(df_pair["z_lsq"], df_pair["fwd"])
        msr_usd = _mean_signed_return(df_pair["z_usd"], df_pair["fwd"])
        msr_lsq = _mean_signed_return(df_pair["z_lsq"], df_pair["fwd"])

        summaries.append({
            "pair": pair,
            "corr": corr,
            "disagree_rate": disagree_rate,
            "acc_usd": acc_usd,
            "acc_lsq": acc_lsq,
            "msr_usd": msr_usd,
            "msr_lsq": msr_lsq,
            "n": len(df_pair),
        })

        df_pair["pair"] = pair
        all_rows.append(df_pair)

    if not summaries:
        print("No usable pairs with IRS signals.")
        return

    summary_df = pd.DataFrame(summaries).sort_values("corr", ascending=False)

    print("\nSummary by pair (corr, disagree_rate, acc_usd, acc_lsq):")
    for _, row in summary_df.iterrows():
        print(
            f"  {row['pair']:<7} corr={row['corr']:.4f} | disagree={row['disagree_rate']:.2%} | "
            f"acc_usd={row['acc_usd']:.2%} acc_lsq={row['acc_lsq']:.2%}"
        )

    all_df = pd.concat(all_rows, axis=0)

    # Residual windows assessment
    print("\nResidual window assessment (top |delta|):")
    for pct in TOP_PCTS:
        thresh = all_df["delta"].abs().quantile(1 - pct)
        subset = all_df[all_df["delta"].abs() >= thresh]
        acc_usd = _directional_accuracy(subset["z_usd"], subset["fwd"])
        acc_lsq = _directional_accuracy(subset["z_lsq"], subset["fwd"])
        msr_usd = _mean_signed_return(subset["z_usd"], subset["fwd"])
        msr_lsq = _mean_signed_return(subset["z_lsq"], subset["fwd"])
        print(
            f"  Top {pct:.0%}: n={len(subset)} | acc_usd={acc_usd:.2%} acc_lsq={acc_lsq:.2%} | "
            f"msr_usd={msr_usd:.6f} msr_lsq={msr_lsq:.6f}"
        )

    # Plots
    os.makedirs("docs/assets/irs", exist_ok=True)

    if PLOT_PAIR in pairs:
        df_pair = all_df[all_df["pair"] == PLOT_PAIR]
        plt.figure(figsize=(7, 6))
        plt.scatter(df_pair["z_usd"], df_pair["z_lsq"], s=6, alpha=0.3)
        lim = np.nanmax(np.abs(df_pair[["z_usd", "z_lsq"]].values))
        plt.plot([-lim, lim], [-lim, lim], color="black", linewidth=1)
        plt.title(f"{PLOT_PAIR}: IRS Z LSQ vs USD-leg")
        plt.xlabel("Z USD-leg")
        plt.ylabel("Z LSQ")
        plt.grid(True, alpha=0.3)
        out_path = f"docs/assets/irs/irs_residual_scatter_{PLOT_PAIR.lower()}.png"
        plt.tight_layout()
        plt.savefig(out_path)
        plt.close()
        print(f"\nPlot saved: {out_path}")

    # Summary bar plot
    labels = ["All", "Top 5%", "Top 1%"]
    acc_usd_vals = []
    acc_lsq_vals = []

    # All
    acc_usd_vals.append(_directional_accuracy(all_df["z_usd"], all_df["fwd"]))
    acc_lsq_vals.append(_directional_accuracy(all_df["z_lsq"], all_df["fwd"]))

    # Top 5%, Top 1%
    for pct in [0.05, 0.01]:
        thresh = all_df["delta"].abs().quantile(1 - pct)
        subset = all_df[all_df["delta"].abs() >= thresh]
        acc_usd_vals.append(_directional_accuracy(subset["z_usd"], subset["fwd"]))
        acc_lsq_vals.append(_directional_accuracy(subset["z_lsq"], subset["fwd"]))

    x = np.arange(len(labels))
    width = 0.35
    plt.figure(figsize=(8, 4))
    plt.bar(x - width / 2, acc_usd_vals, width, label="USD-leg")
    plt.bar(x + width / 2, acc_lsq_vals, width, label="LSQ")
    plt.xticks(x, labels)
    plt.ylabel("Directional Accuracy")
    plt.title("IRS Directional Accuracy: LSQ vs USD-leg")
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()
    out_path = "docs/assets/irs/irs_residual_accuracy_summary.png"
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Plot saved: {out_path}")


if __name__ == "__main__":
    audit_residual_alpha()
