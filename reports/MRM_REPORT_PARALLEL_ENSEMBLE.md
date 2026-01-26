
# MRM Audit Report: Parallel Ensemble Strategy V2.1.0

**Date**: 2026-01-24
**Strategy**: Parallel Cascade Ensemble (`vel_10` + `vel_5` + `rev_5`)
**Test Period**: 2024-06-03 to 2025-12-31 (Out-of-Sample)
**Status**: **PASSED** ✅

---

## 1. Executive Summary
The Parallel Ensemble strategy has passed the formal Model Risk Management (MRM) audit with exceptional risk-adjusted returns. The strategy utilizes a "Profit Stacking" logic where multiple high-precision models can trade simultaneously during high-velocity moves.

| Key Metric | Result | Limit / Goal | Verdict |
| :--- | :--- | :--- | :--- |
| **Sharpe Ratio** | **2.57** | > 1.50 | **EXCELLENT** |
| **Win Rate** | **70.1%** | > 60% | **PASSED** |
| **Max Drawdown** | **-123.5 BPS** | < 500 BPS | **PASSED** |
| **Total PnL** | **+3,986 BPS** | Positive | **PASSED** |

---

## 2. Trade Activity
*   **Total Trades**: 4,266
*   **Daily Frequency**: ~7.4 Trades/Day
*   **Avg PnL per Trade**: +0.93 BPS (Net of Fees)

### Model Contributions
| Model | Role | Trades | Precision | Contribution |
| :--- | :--- | :--- | :--- | :--- |
| **Vel_5** | Cash Flow | ~3,042 | 70.5% | **Primary Alpha** |
| **Vel_10** | Momentum | ~993 | 68.2% | **Profit Booster** |
| **Rev_5** | Sniper | ~231 | 72.7% | **Diversification** |

---

## 3. Risk Profile
The strategy demonstrates extreme robustness.
*   **Max Drawdown**: Only **-123.5 BPS** (~1.2% Equity).
    *   This is significantly below the FTMO daily limit of 500 BPS (5%).
    *   The strategy has a 4x Safety Margin against the max loss limit.
*   **Worst Day**: -100.0 BPS (1% Loss).

## 4. Configuration Used
*   **Spread Cost**: 1.0 BPS (Conservative)
*   **Commission**: 0.5 BPS (Standard)
*   **Regime Gates**:
    *   High Velocity models **OFF** if `avg_dur_5bps > 3.3`.
    *   Spread Filter: **OFF** if Spread > 0.6 pips (Vel_5).

## 5. Conclusion
The strategy is mathematically validated for production deployment. The high Sharpe Ratio (2.57) indicates a smooth equity curve with minimal volatility relative to returns.

**Recommendation**: **DEPLOY TO PRODUCTION**
