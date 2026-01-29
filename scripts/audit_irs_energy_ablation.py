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

TIMEFRAME = "1h"
TARGET_PAIR = "EURGBP"
START_DATE = "2018-01-01"
OOS_START = "2024-01-01"
Z_THRESHOLD = 2.0
EXIT_Z = 0.0
MIN_GAP_BPS = 25.0

BASKET_G8 = {"USD", "EUR", "GBP", "JPY", "AUD", "CAD", "CHF", "NZD"}
BASKET_METALS = BASKET_G8 | {"XAU", "XAG"}
BASKET_G11 = BASKET_METALS | {"XBR"}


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


def resample_prices(prices: pd.DataFrame) -> pd.DataFrame:
    if TIMEFRAME == "15m":
        return prices
    rule = {"1h": "1h", "4h": "4h"}.get(TIMEFRAME)
    if not rule:
        raise ValueError(f"Unsupported TIMEFRAME: {TIMEFRAME}")
    return prices.resample(rule).last()


def allowed_pair(gen: IRSGenerator, pair: str, basket: set[str]) -> bool:
    parsed = gen._parse_pair(pair)
    if not parsed:
        return False
    base, quote = parsed
    return base in basket and quote in basket


def simulate_reversion_pnl(z: pd.Series, price: pd.Series) -> np.ndarray:
    z = z.copy()
    price = price.copy()
    df = pd.concat([z, price], axis=1).dropna()
    if df.empty:
        return np.array([])

    z = df.iloc[:, 0]
    price = df.iloc[:, 1]
    returns = np.log(price).diff().shift(-1)

    pos = 0
    pnl = []
    for i in range(len(z)):
        val = z.iloc[i]
        if pos == 0:
            if val > Z_THRESHOLD:
                pos = -1
            elif val < -Z_THRESHOLD:
                pos = 1
        else:
            if pos == 1 and val >= EXIT_Z:
                pos = 0
            elif pos == -1 and val <= EXIT_Z:
                pos = 0
        r = returns.iloc[i]
        pnl.append(pos * r if not np.isnan(r) else 0.0)

    return np.cumsum(pnl) * 10000


def run_variant(name: str, basket: set[str], prices: pd.DataFrame) -> tuple[np.ndarray, float]:
    gen = IRSGenerator(timeframe_hours=1.0, index_mode="lsq", loo_scope="all", min_gap_bps=MIN_GAP_BPS)

    keep_cols = [c for c in prices.columns if allowed_pair(gen, c, basket)]
    if TARGET_PAIR not in keep_cols:
        raise RuntimeError(f"Target pair {TARGET_PAIR} missing for basket {name}")

    sub = prices[keep_cols]
    sigs = gen.generate_signals(sub)
    z = sigs.get(f"{TARGET_PAIR}_Z")
    if z is None:
        raise RuntimeError(f"Missing Z series for {TARGET_PAIR} in basket {name}")

    pnl = simulate_reversion_pnl(z, sub[TARGET_PAIR])
    final = pnl[-1] if len(pnl) else 0.0
    return pnl, final


def main() -> None:
    print("=== IRS Energy Ablation Audit (LSQ, Rule-Based) ===")
    prices = load_prices()
    prices = resample_prices(prices)
    print(f"Dataset range: {prices.index.min()} to {prices.index.max()} ({len(prices)} bars)")

    results = []
    pnl_series = {}
    for name, basket in [
        ("Fiat (G8)", BASKET_G8),
        ("Metals (G8+XAU+XAG)", BASKET_METALS),
        ("Metals+Energy (G11)", BASKET_G11),
    ]:
        pnl, final = run_variant(name, basket, prices)
        pnl_series[name] = pnl
        results.append((name, final))
        print(f"{name}: {final:.2f} BPS")

    os.makedirs("docs/assets/irs", exist_ok=True)
    plt.figure(figsize=(12, 6))
    for name, pnl in pnl_series.items():
        plt.plot(pnl, label=name, alpha=0.9)
    plt.title(f"{TARGET_PAIR}: Energy Ablation (LSQ, {TIMEFRAME})")
    plt.ylabel("Cumulative BPS")
    plt.legend()
    plt.grid(True)
    out_path = "docs/assets/irs/irs_energy_comparison.png"
    plt.savefig(out_path)
    print(f"Plot saved: {out_path}")

    # Save summary CSV
    summary_path = "docs/irs_energy_ablation_summary.csv"
    pd.DataFrame(results, columns=["variant", "cumulative_bps"]).to_csv(summary_path, index=False)
    print(f"Summary saved: {summary_path}")


if __name__ == "__main__":
    main()
