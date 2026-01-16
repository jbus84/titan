# Limit Order Strategy Documentation

## Overview
This document details the validated "Fade-On-Close" limit order strategies for Gold (XAUUSD), GBPUSD, and USDJPY. These strategies exploit mean-reversion behavior after significant price moves.

## Core Logic: "Fade-On-Close"
Unlike standard limit orders that rest in the book, these strategies are **execution-based**:
1.  **Monitor**: Wait for a 15-minute bar to close.
2.  **Trigger**: Check if `(Close - PrevClose) / PrevClose` exceeds the `Limit Threshold` (in basis points).
    *   **Buy Trigger**: Return < -Limit (Drop)
    *   **Sell Trigger**: Return > +Limit (Rally)
3.  **Execute**: If triggered, enter a Market Order immediately at the Close.
4.  **Exit**: Hold for exactly **1 bar (15 minutes)** and exit Market on Close.

---

## 1. Production Strategy (Gold)
**Asset**: XAUUSD (Gold)
**Direction**: BUY Only ("The Falling Knife")
**Threshold**: **40 bps** (0.40%)
**Hours**: All (24/7)
**Performance (2025)**:
*   **Net PnL**: +2.56 bps per trade
*   **Win Rate**: 63%
*   **Volume**: ~170 trades/year
*   **Status**: **APPROVED**. Consistent monthly performance (excluding May '25).

## 2. Liquid Hour Strategies (FX)
These strategies **only** operate during Liquid Hours (07:00 - 20:00 UTC) to avoid toxic spreads.

### GBPUSD "Fade Fix"
**Direction**: SELL Only
**Threshold**: **7 bps**
**Hour**: **16:00 UTC** (London Close / Fix)
**Performance**:
*   **Net Edge**: +12.19 bps (Limit 7), +5.11 bps (Limit 5)
*   **Logic**: Institutional flows at the fix often reverse immediately.

### USDJPY "London Dip"
**Direction**: BUY Only
**Threshold**: **15 bps**
**Hour**: **09:00 UTC** (London Morning)
**Performance**:
*   **Net Edge**: +4.62 bps
*   **Logic**: Morning liquidity flushes in London are bought up.

---

## 3. ML Research Pools (High Volume)
These settings generate massive trade volume with near-breakeven performance, serving as ideal datasets for Machine Learning optimization.

| Asset | Type | Limit | Volume/Yr | Net PnL |
|-------|------|-------|-----------|---------|
| **EURUSD** | Buy | 7 bps | **5,978** | -0.22 bps |
| **EURUSD** | Sell | 7 bps | **5,760** | -0.21 bps |
| **GBPUSD** | Buy | 9 bps | **4,911** | -0.18 bps |

**Goal**: Filter these pools to find the top 50% "Winners".

---

## Scripts & Usage
**Script**: `src/strategy/limit_order_backtest.py`

### Running a Sweep
Adjust the `range()` in the `__main__` block to test new limits.
```bash
python3 src/strategy/limit_order_backtest.py
```
*Note: Ensure `mode='fade_on_close'` is set.*

### Caching
The script automatically caches 15m bar data to `data/cache_{PAIR}_15m.parquet` to speed up subsequent runs.
