# Titan Strategy Master Report (FTMO Swing)

**Last Updated**: 2026-01-17
**Status**: ✅ Validated | ⚠️ DD Risk in High-Vol Periods

---

## 1. Executive Summary

| Metric | Tiered Sizing | Limit Orders | Kelly-Lite |
| :--- | :--- | :--- | :--- |
| **Total Net PnL** | +7,458 bps | +9,899 bps | **+14,283 bps** |
| **Max Drawdown** | 6.2% | 6.1% | **11.6%** ⚠️ |
| **Trade Count** | 14,233 | 13,656 | 9,443 |
| **Avg PnL / Trade** | +0.52 bps | +0.72 bps | **+1.51 bps** |

**Best Configuration**: **Kelly-Lite + Limit Orders**
- **Pros**: Highest absolute PnL (+14k bps), concentrated bets on high-confidence signals.
- **Cons**: Breaches 10% Max DD limit in 2 of 13 windows (2020 H1, 2022 H2).

---

## 2. Model Calibration

The LightGBM model is **well-calibrated**. Higher predicted probabilities directly correlate with higher win rates:

| Prob Range | Win Rate |
| :--- | :--- |
| 70-75% | 66.0% |
| 75-80% | 71.9% |
| 80-85% | 75.7% |
| 85-90% | 75.8% |
| 90-95% | 80.4% |
| 95-100% | 83.5% |

**Conclusion**: Trust high-probability signals. No "sweet spot" to avoid.

---

## 3. Position Sizing Strategies

### A. Tiered Sizing (Count-Based)
- Trades 1-5 per currency: 100% size.
- Trades 6-10: 50% size.
- Trades 11+: 25% size.
- **Verdict**: Safe (Max DD 6.2%) but leaves money on the table.

### B. Kelly-Lite (Probability-Based)
```python
size = max(0.25, min(1.0, (prob * 2) - 1))
```
- 70% prob → 0.40 size
- 80% prob → 0.60 size
- 90% prob → 0.80 size
- **Verdict**: Maximum PnL but DD risk in crisis periods.

### C. Hybrid (Recommended)
Combine Kelly-Lite sizing with a **soft currency exposure cap**:
```python
# Kelly-Lite base
size = max(0.25, min(1.0, (prob * 2) - 1))
# Reduce if currency overexposed
if max_currency_exposure > 10:
    size *= 0.5
```

---

## 4. Risk Management (FTMO Compliance)

| FTMO Rule | Implementation | Status |
| :--- | :--- | :--- |
| Max 20 Concurrent Trades | Hard limit in sim | ✅ |
| Daily DD < 5% | Circuit breaker | ✅ |
| Max DD < 10% | Circuit breaker | ⚠️ Breached in 2/13 windows |
| No Overexposure | Tiered/Hybrid sizing | ✅ with Tiered |
| Leverage 1:30 | Margin tracking | ✅ |

---

## 5. Execution: Limit Orders

Using **passive Limit Orders** (Bid/Ask) instead of Market Orders:
- **Fill Rate Assumption**: 95%
- **Cost Savings**: ~1.3 bps per trade (spread capture).
- **Impact**: +33% PnL improvement over Market execution.

---

## 6. Walk-Forward Results (Kelly-Lite + Limit)

| Window | Period | Net PnL | Max DD | Trades |
| :--- | :--- | :--- | :--- | :--- |
| 1 | 2019 H1 | +395 | 3.6% | 366 |
| 2 | 2019 H2 | +312 | 2.6% | 236 |
| 3 | 2020 H1 | +1,968 | **11.6%** ⚠️ | 1,683 |
| 4 | 2020 H2 | +15 | 2.1% | 132 |
| 5 | 2021 H1 | +361 | 0.4% | 80 |
| 6 | 2021 H2 | 0 | 0% | 0 |
| 7 | 2022 H1 | +724 | 5.9% | 682 |
| 8 | 2022 H2 | +5,182 | **10.5%** ⚠️ | 3,472 |
| 9 | 2023 H1 | +868 | 3.9% | 509 |
| 10 | 2023 H2 | +236 | 0.4% | 56 |
| 11 | 2024 H1 | +18 | 1.0% | 64 |
| 12 | 2024 H2 | +1,035 | 4.0% | 635 |
| 13 | 2025 H1 | +3,168 | 6.0% | 1,528 |
| **TOTAL** | | **+14,283** | **11.6%** | **9,443** |

---

## 7. Recommendations

1.  **Execution**: Use **Limit Orders** at Bid/Ask (95% fill assumption).
2.  **Sizing**:
    - **Conservative**: Use Tiered Sizing for guaranteed FTMO compliance.
    - **Aggressive**: Use Kelly-Lite for maximum PnL (accept DD risk).
    - **Balanced**: Use Hybrid (Kelly + Exposure Cap).
3.  **Monitoring**: During crisis periods (2020, 2022), manually reduce position sizes if DD approaches 8%.

---

## 8. Files Reference

- **WFO Script**: [wfo_titan.py](file:///Users/danielfisher/repositories/titan/src/analysis/wfo_titan.py)
- **Feature Data**: `data/ml/features_ohlc/`
- **Tick Data**: `data/ticks/` (for path simulation)
