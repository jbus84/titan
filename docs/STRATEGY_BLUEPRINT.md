# Strategy Blueprint: The "Vanguard Restoration" Protocol (2025)

## Executive Summary
This document defines the final production strategy for the Titan Bot, optimized for the 2024/2025 market regimes. All performance metrics are derived from **High-Fidelity Tick Audits (Bid/Ask)**, not theoretical mid-price models.

The strategy uses a **Parallel Ensemble** of high-precision models, filtered by a strict **Regime Speedometer** and **Execution Tiers**.

---

## 1. The Model Ensemble (Realistic Metrics)

### `vel_10`: The Momentum Engine
*   **Job**: Capture robust 10 BPS directional moves in trending environments.
*   **Realistic WR**: **61.9%** (2025 Tick Audit).
*   **Theoretical potential**: 72.1% (Gross WR).
*   **Cost Sensitivity**: High. 1.0 pip spread consumes ~15% of Alpha.
*   **Threshold**: **0.60** (Optimized for 2025).
*   **Regime**: High Velocity (`dur_5bps < 3.3` & `dur_3bps < 2.5`).

### `vel_5`: The Cash Flow Engine
*   **Job**: Scalp high-frequency 5 BPS moves.
*   **Realistic WR**: **58.3%** (2025 Tick Audit).
*   **Cost Sensitivity**: Extreme. Requires spreads < 0.6 pips.
*   **Threshold**: **0.60**.
*   **Regime**: High Velocity only.

### `rev_5`: The Sniper
*   **Job**: Fade exhaustion in Mean Reversion regimes.
*   **Realistic WR**: **55.4%** (Tick Audit).
*   **Threshold**: **0.62**.
*   **Regime**: Mean Reversion (`dur_5bps` 3.3-4.3).

---

## 2. Portfolio Execution Tiers
Not all currencies are created equal under the "Spread Tax." We organize the universe into three tiers based on **Economic Breath**.

| Tier | Currency Pairs | Execution Logic | Hard Guardrail |
| :--- | :--- | :--- | :--- |
| **Tier 1 (Market)** | EURUSD, USDJPY, EURJPY, GBPUSD | Market Orders | Spread < 1.0 Pips |
| **Tier 2 (Limit)** | AUDUSD, NZDUSD, USDCHF, EURCHF | Passive Limit (-1 BPS) | Spread < 1.5 Pips |
| **Tier 3 (Block)** | AUDCAD, NZDCAD, GBPCAD, Crosses | **EXCLUDED** | High Friction Leakage |

---

## 3. The "Reality Tax" Guardrails
To protect the account from alpha-leakage, the following guardrails are enforced at the API level:

1.  **Alignment Lock**: All trades enter at the **Bar-End** (Wait for signal confirmation).
2.  **Spread Filter**: Any signal with `current_spread > 1.2 Pips` is automatically discarded.
3.  **Persistence Filter**: `min_efficiency = 0.010` (Stay out of "Fast Noise" choppy regimes).

---

## 4. Projected Annual Capacity
*Conservative estimates based on Tier 1 & 2 Portfolio (8 Pairs).*

| Metric | @ 0.60 (Vanguard) | @ 0.52 (Legacy) | Note |
| :--- | :--- | :--- | :--- |
| **Yearly Trades** | **~800 - 1,200** | **~3,000 - 4,000** | Volume vs Precision tradeoff |
| **Weekly Trades** | **~15 - 23** | **~50 - 80** | |
| **Daily Trades** | **~3 - 5** | **~10 - 15** | |
| **Precision** | **~62% (Vetted)** | *~55% (Unvetted)* | Tick-based Bid/Ask reality |

---

## 5. Implementation Path
1.  **Configure API**: Apply Tier-1 and Tier-2 pair lists only.
2.  **Set Thresholds**: Enforce `vel_10 @ 0.60` as the primary driver for Vanguard precision.
3.  **Monitor Ticks**: Continuous parity audit between live execution and the Tick Engine.
