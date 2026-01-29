import os
import pandas as pd
import numpy as np

TF_LABEL = os.getenv("IRS_TF_LABEL", "5m")
INPUT_PATH = os.getenv("IRS_TRADES_PATH", f"data/processed/irs_ml_trades_{TF_LABEL}.parquet")
OUT_SUMMARY = f"docs/irs_trade_portfolio_summary_{TF_LABEL}_{{mode}}.csv"
OUT_CURVE = f"docs/irs_trade_portfolio_curve_{TF_LABEL}_{{mode}}.csv"

START_CAPITAL = float(os.getenv("IRS_START_CAPITAL", "1000000"))
FIXED_NOTIONAL = float(os.getenv("IRS_FIXED_NOTIONAL", "10000"))
EQUITY_PCT = float(os.getenv("IRS_EQUITY_PCT", "0.01"))

MAX_DD_DAY = float(os.getenv("IRS_MAX_DD_DAY", "0.05"))
MAX_DD_TOTAL = float(os.getenv("IRS_MAX_DD_TOTAL", "0.10"))
DISABLE_RISK_STOPS = os.getenv("IRS_DISABLE_RISK_STOPS", "0") == "1"
SIZING_MODE = os.getenv("IRS_SIZING_MODE", "min")  # min, max, fixed, pct
LOT_SIZE = os.getenv("IRS_LOT_SIZE")
CONTRACT_FX = float(os.getenv("IRS_CONTRACT_FX", "100000"))
CONTRACT_XAU = float(os.getenv("IRS_CONTRACT_XAU", "100"))
CONTRACT_XAG = float(os.getenv("IRS_CONTRACT_XAG", "5000"))
CONTRACT_XBR = float(os.getenv("IRS_CONTRACT_XBR", "1000"))

FX_USD_BASE = {"USDJPY", "USDCAD", "USDCHF"}
METAL_CONTRACTS = {
    "XAUUSD": CONTRACT_XAU,
    "XAGUSD": CONTRACT_XAG,
    "XBRUSD": CONTRACT_XBR,
}


def _notional_from_lot(pair: str, entry_price: float, lot_size: float) -> float:
    if pair in METAL_CONTRACTS:
        return lot_size * METAL_CONTRACTS[pair] * entry_price
    if pair in FX_USD_BASE:
        return lot_size * CONTRACT_FX
    # USD-quote FX
    return lot_size * CONTRACT_FX * entry_price


def main() -> None:
    if not os.path.exists(INPUT_PATH):
        raise RuntimeError(f"Missing trade list: {INPUT_PATH}")

    trades = pd.read_parquet(INPUT_PATH)
    if "is_oos" in trades.columns:
        trades = trades[trades["is_oos"]]
    trades = trades.dropna(subset=["entry_time", "exit_time", "net_bps"])
    if trades.empty:
        raise RuntimeError("No trades found after filtering.")

    trades = trades.sort_values(["entry_time", "exit_time"]).reset_index(drop=True)

    if LOT_SIZE is not None and SIZING_MODE == "lot_only":
        mode_label = "lot_only"
    elif LOT_SIZE is not None:
        mode_label = "lot_cap"
    else:
        mode_label = SIZING_MODE

    events = []
    for idx, row in trades.iterrows():
        entry_ts = pd.Timestamp(row["entry_time"])
        exit_ts = pd.Timestamp(row["exit_time"])
        events.append((entry_ts, 1, idx))  # entry
        events.append((exit_ts, 0, idx))   # exit first at same ts
    events.sort(key=lambda x: (x[0], x[1]))

    equity = START_CAPITAL
    peak_equity = START_CAPITAL
    day_start_equity = START_CAPITAL
    current_day = None
    daily_block = False
    account_block = False

    open_trades = {}
    curve = []
    skipped_entries = 0
    executed_entries = 0

    for ts, etype, idx in events:
        day = ts.date()
        if current_day is None or day != current_day:
            current_day = day
            day_start_equity = equity
            daily_block = False

        if etype == 0:
            # exit
            if idx not in open_trades:
                continue
            trade = open_trades.pop(idx)
            pnl = trade["notional"] * (trade["net_bps"] / 10000.0)
            equity += pnl
            peak_equity = max(peak_equity, equity)

            if equity <= peak_equity * (1.0 - MAX_DD_TOTAL):
                account_block = True

            if equity <= day_start_equity * (1.0 - MAX_DD_DAY):
                daily_block = True

            curve.append({"timestamp": ts, "equity": equity})
            continue

        # entry
        if (account_block or daily_block) and not DISABLE_RISK_STOPS:
            skipped_entries += 1
            continue

        pct_notional = equity * EQUITY_PCT
        if LOT_SIZE is not None:
            lot = float(LOT_SIZE)
            pair = trades.loc[idx]["pair"]
            entry_price = float(trades.loc[idx]["entry_price"])
            desired = _notional_from_lot(pair, entry_price, lot)
            if SIZING_MODE == "lot_only":
                notional = desired
                sizing_mode = "lot_only"
            else:
                cap = min(FIXED_NOTIONAL, pct_notional)
                notional = min(desired, cap)
                sizing_mode = "lot_cap"
        else:
            if SIZING_MODE == "fixed":
                notional = FIXED_NOTIONAL
            elif SIZING_MODE == "pct":
                notional = pct_notional
            elif SIZING_MODE == "max":
                notional = max(FIXED_NOTIONAL, pct_notional)
            else:
                notional = min(FIXED_NOTIONAL, pct_notional)
            sizing_mode = SIZING_MODE
        if notional <= 0:
            skipped_entries += 1
            continue

        row = trades.loc[idx]
        open_trades[idx] = {
            "net_bps": float(row["net_bps"]),
            "notional": notional,
        }
        executed_entries += 1

    # Build summary
    curve_df = pd.DataFrame(curve).drop_duplicates("timestamp").sort_values("timestamp")
    if curve_df.empty:
        raise RuntimeError("No exits recorded; unable to compute portfolio stats.")

    eq = curve_df["equity"].to_numpy()
    peak = np.maximum.accumulate(eq)
    drawdown = (eq / peak) - 1.0
    max_dd = float(drawdown.min())

    # Max daily drawdown (approx using exit-equity path)
    curve_df["date"] = curve_df["timestamp"].dt.date
    daily_start = curve_df.groupby("date")["equity"].first()
    daily_min = curve_df.groupby("date")["equity"].min()
    daily_dd = (daily_min / daily_start) - 1.0
    max_daily_dd = float(daily_dd.min()) if not daily_dd.empty else np.nan

    total_return = eq[-1] / START_CAPITAL - 1.0
    # Approx annual return from first to last exit
    years = (curve_df["timestamp"].iloc[-1] - curve_df["timestamp"].iloc[0]).total_seconds() / (365.25 * 24 * 3600)
    ann_return = (1.0 + total_return) ** (1.0 / years) - 1.0 if years > 0 else np.nan

    summary = pd.DataFrame([{
        "sizing_mode": mode_label,
        "lot_size": float(LOT_SIZE) if LOT_SIZE is not None else np.nan,
        "start_capital": START_CAPITAL,
        "fixed_notional": FIXED_NOTIONAL,
        "equity_pct": EQUITY_PCT,
        "max_dd_day": MAX_DD_DAY,
        "max_dd_total": MAX_DD_TOTAL,
        "executed_entries": executed_entries,
        "skipped_entries": skipped_entries,
        "open_trades_end": len(open_trades),
        "final_equity": eq[-1],
        "total_return": total_return,
        "ann_return": ann_return,
        "max_drawdown": max_dd,
        "max_daily_drawdown": max_daily_dd,
    }])

    os.makedirs(os.path.dirname(OUT_SUMMARY.format(mode=mode_label)), exist_ok=True)
    summary_path = OUT_SUMMARY.format(mode=mode_label)
    curve_path = OUT_CURVE.format(mode=mode_label)
    summary.to_csv(summary_path, index=False)
    curve_df.to_csv(curve_path, index=False)

    print(f"Saved summary: {summary_path}")
    print(f"Saved curve: {curve_path}")


if __name__ == "__main__":
    main()
