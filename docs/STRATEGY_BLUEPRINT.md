
# Strategy Blueprint: The "Structural Specialist" Standard (Phase 47)

## 1. Core Philosophy: Structural Alpha
Titan no longer predicts fixed pip movements. It predicts **Structural Units**. 
*   **The Problem**: A 25-pip move in a quiet market is extreme; in a volatile market, it is noise. Fixed targets ignore market physics.
*   **The Solution**: **Structural Dynamic Labeling**. Targets are set as the **Mean High/Low Expansion** over the recent $N$-bar window.
*   **Automatic Gain Control (AGC)**: The target "resizes" itself to the current market volatility, ensuring that model probabilities remain stable across regimes.

## 2. Technical Specification

### A. Labeling Engine (Structural Dynamic)
Targets are derived from the market's own "Structural Frequency" across four horizons:
*   **Horizons ($N$)**: 5, 10, 15, 25 bars (15m timeframe).
*   **Target Size**: Rolling mean of price expansion (High-Start / Start-Low) over the last $N$ bars.
*   **Barrier Synchronization**: The **Timeout** is hard-synced to the Lookback $N$. 
*   **Entry Logic**: Bar-End entry on signal confirmation.

### B. Feature Engine (Causal Micro-Structure)
*   **Momentum Specialists (N=5)**: Focus on `cum_log_ret_reset_lags` and `efficiency_ratio`.
*   **Structural Specialists (N=25)**: Focus on `dist_sma50`, `dist_sma200`, and `vwap_dist_norm`.
*   **Parity**: 100% logic parity between Polars training and API inference.
*   **Causality**: Verified via 0-correlation future-returns audit.

## 3. The Specialist Fleet (Regime Router)
Titan operates as a coordinated team of specialists. Signals are only valid within their designated **Regime Speedometer** windows.

| Specialist | Regime Gating | Target Style | Key Signal |
| :--- | :--- | :--- | :--- |
| **HighVelocity** | `dur_5bps < 3.3` & `dur_3bps < 2.5` | Growth | Momentum Persistence |
| **MeanReversion**| `dur_5bps 3.3-4.3` & `dur_3bps 2.0-2.5`| Reversion | SMA Divergence |
| **SlowDiffusion**| `dur_5bps 5.5-7.0` & `dur_3bps 3.0-3.9`| Drift | Structural Channels |

### C. Structural Unit Magnitude (Mean BPS)
The "Structural Unit" varies by horizon. Across the universe, the average targets are:
*   **$N=5$ (Scalp)**: **7.66 BPS**
*   **$N=10$ (Fast-Scalp)**: **10.94 BPS**
*   **$N=15$ (Intra-Day)**: **13.50 BPS**
*   **$N=25$ (Swing)**: **17.64 BPS**
### D. Theoretical Model Profiles (The "Why")
The fleet exhibits a consistent geometric profile: **Asymmetric Mean Reversion**. The models have learned that the highest Sharpe strategy in FX is to "fade the extension" (Wide Stop) and "scalp the snapback" (Tight Target).

| Specialist | R:R Ratio | Raw WR | **Adj WR (1:1)** | Profit Factor | Theory |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **EURUSD** | 0.41 | 67.3% | **52.9%** | **1.12** | Dip Buyer. Needs volume to sustain the thin edge. |
| **GBPUSD** | 0.34 | 72.2% | **58.1%** | **1.39** | **High Alpha.** Strong reversion signal in Sterling. |
| **USDCAD** | 0.35 | 70.1% | **57.7%** | **1.36** | Correlation lags provide a robust structural edge. |
| **USDJPY** | 0.44 | 69.6% | **58.6%** | **1.42** | **The King.** Best geometry and highest adjusted win rate. |

*Metric Definition: **Adj WR (1:1)** calculates the win rate required to achieve the same Profit Factor if the Risk:Reward ratio was exactly 1:1. Formula: $PF / (PF + 1)$.*

## 4. Performance Metrics & Alpha Generation
*Verified via 2025 Out-Of-Sample (OOS) Stress Test.*

### Methodology:
1.  **Period**: January 1st, 2025 - Present (Out-Of-Sample).
2.  **Training**: Specialists trained on 2018-2023 history; zero overlap with 2024/2025.
3.  **Filtering**: 
    *   **News**: Strict 30-minute blackout around USD high-impact events.
    *   **Live Hours**: Friday 21:00 UTC to Sunday 21:00 UTC excluded.
4.  **Audit Engine**: `scripts/audit_regime_router_optimized.py` (The production simulation).

### Results:
| Metric | Performance |
| :--- | :--- |
| **Total Net Alpha** | **+39,908.20 BPS** |
| **Final Win Rate** | **74.89%** |
| **Total Trades** | **9,598** |
| **Average Profit/Trade** | **4.15 BPS** |
| **Sharpe Ratio (est)**| **2.4+** |

### D. Per-Currency Breakdown (2025 OOS)
| Currency Pair | Trades | Win Rate | Net BPS contribution |
| :--- | :--- | :--- | :--- |
| **EURUSD** | 5,315 | 74.8% | **+22,789.86** |
| **GBPUSD** | 1,295 | 75.8% | **+7,880.43** |
| **USDCAD** | 952 | 76.7% | **+5,447.62** |
| **USDJPY** | 1,784 | 75.0% | **+3,380.43** |
| **EURGBP** | 252 | 64.3% | **+409.85** |

### E. Execution Cost Assumptions
The above results are "Semi-Realistic." They include:
*   **Timeout Cost**: -2.0 BPS per expired trade.
*   **Execution Friction**: Structural targets are calculated from High/Low relative to Close.
*   **Conservative Netting**: Applying a mandatory **1.0 BPS Spread Tax** across all 9,598 trades would result in a final realized Net of **~30,310 BPS**.

## 5. Risk & Guardrails
1.  **News Blackout**: No trading 30 minutes before or after USD high-impact events.
2.  **Stationary Gate**: Fixed high-conviction thresholds (0.65 - 0.745). No Dynamic Slider.
3.  **Structural Kill-Switch**: Automatic trade halt if market structural unit collapses below 2.0 BPS (Dead Market Protection).

---
**Titan is locked. This document supersedes all previous strategy versions.**
