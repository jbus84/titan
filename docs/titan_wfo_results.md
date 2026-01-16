# Titan Walk-Forward Optimization Report

## Executive Summary

**Titan** is a cross-currency ML regime-based trading strategy validated through rigorous Walk-Forward Optimization (WFO).

| Metric | Value |
|--------|-------|
| **Test Period** | 2019 H1 - 2025 H1 (6.5 years) |
| **Windows Tested** | 13 (6-month periods) |
| **All Windows Positive** | ✅ Yes |
| **Total Net PnL** | **+42,035 bps** |
| **Total Trades** | 11,948 |
| **Average TP Hit Rate** | 61.0% |
| **Maximum Drawdown** | 1,604 bps |

---

## 1. Methodology

### Training Protocol
- **Expanding Window**: Each model trains on ALL data from 2018 up to the test period
- **No Lookahead**: Model only uses information available before test start
- **Retraining**: Fresh model trained for each 6-month window

### Feature Set (Final)
```
Base Features:
- vol_24h, vol_4h, vol_1h (Volatility at multiple horizons)
- rsi_14 (Momentum)
- roc_1h, roc_4h (Rate of Change)
- dist_sma50, dist_sma200 (Trend Distance)
- stoch_24h (Stochastic)
- rv_15m, spread_avg, tick_count (Microstructure)

Additional Features:
- pair_id (Symbol encoding)
- hour, dow (Time of Day, Day of Week)
```

### Trade Execution
- **Entry**: Limit Order at Bid (+0.5 bps edge)
- **Take Profit**: +20 bps
- **Stop Loss**: -30 bps
- **Hold Period**: Max 4 hours
- **Path Simulation**: Tick-by-tick TP/SL race

---

## 2. Model Metrics by Window

| Window | Test Period | Train Size | AUC | Max Prob |
|--------|-------------|------------|-----|----------|
| 1 | 2019 H1 | 1 year | 0.726 | ~0.75 |
| 2 | 2019 H2 | 1.5 years | 0.751 | ~0.78 |
| 3 | 2020 H1 | 2 years | 0.770 | ~0.82 |
| 4 | 2020 H2 | 2.5 years | 0.738 | ~0.76 |
| 5 | 2021 H1 | 3 years | 0.754 | ~0.79 |
| 6 | 2021 H2 | 3.5 years | 0.762 | ~0.80 |
| 7 | 2022 H1 | 4 years | 0.728 | ~0.75 |
| 8 | 2022 H2 | 4.5 years | 0.720 | ~0.74 |
| 9 | 2023 H1 | 5 years | 0.715 | ~0.73 |
| 10 | 2023 H2 | 5.5 years | 0.761 | ~0.79 |
| 11 | 2024 H1 | 6 years | 0.774 | ~0.81 |
| 12 | 2024 H2 | 6.5 years | 0.767 | ~0.80 |
| 13 | 2025 H1 | 7 years | 0.739 | ~0.77 |

**Average AUC: 0.747** (Stable across all windows)

---

## 3. Path Simulation Results (SL/TP)

| Window | Test | Signals | TP% | SL% | Timeout% | Net PnL | MaxDD |
|--------|------|---------|-----|-----|----------|---------|-------|
| 1 | 2019 H1 | 1050 | 29.4 | 17.4 | 53.2 | +82 | 1604 |
| 2 | 2019 H2 | 167 | 59.3 | 26.9 | 13.8 | +771 | 429 |
| 3 | 2020 H1 | 2514 | 63.8 | 31.6 | 4.6 | **+8805** | 900 |
| 4 | 2020 H2 | 241 | 59.8 | 35.7 | 4.5 | +311 | 655 |
| 5 | 2021 H1 | 131 | 61.8 | 25.2 | 13.0 | +1240 | 247 |
| 6 | 2021 H2 | 9 | 77.8 | 11.1 | 11.1 | +116 | 30 |
| 7 | 2022 H1 | 922 | 62.3 | 29.1 | 8.6 | +3705 | 985 |
| 8 | 2022 H2 | 3888 | 61.3 | 30.6 | 8.1 | **+13226** | 1262 |
| 9 | 2023 H1 | 697 | 55.2 | 28.0 | 16.8 | +2092 | 495 |
| 10 | 2023 H2 | 130 | 67.7 | 27.7 | 4.6 | +690 | 186 |
| 11 | 2024 H1 | 106 | 64.2 | 34.0 | 1.8 | +288 | 152 |
| 12 | 2024 H2 | 726 | 60.3 | 33.1 | 6.6 | +2270 | 518 |
| 13 | 2025 H1 | 1367 | 69.9 | 26.2 | 3.9 | **+8439** | 494 |
| **TOTAL** | | **11948** | **61.0** | **29.5** | | **+42035** | 1604 |

### Key Observations
- **2020 H1 (COVID)**: Highest volatility = highest alpha (+8,805 bps)
- **2022 H2 (Rate Hikes)**: Fed tightening = sustained trend momentum (+13,226 bps)
- **2025 H1**: Recent data confirms continued edge (+8,439 bps)
- **2019 H1**: Cold start with limited training = weak performance (+82 bps)

---

## 4. Hourly Trade Distribution

| Hour (UTC) | Trades | TP% | PnL Impact | Recommendation |
|------------|--------|-----|------------|----------------|
| 00:00 | 1,101 | 59.6 | Positive | ✅ Trade |
| 01:00 | 972 | 61.0 | Positive | ✅ Trade |
| 02:00 | 634 | **64.0** | Strong | ✅ Best Asian |
| 03:00 | 498 | 59.6 | Positive | ✅ Trade |
| 04:00 | 498 | 58.6 | Neutral | ✅ Trade |
| 05:00 | 564 | 61.0 | Positive | ✅ Trade |
| 06:00 | 810 | 61.0 | Positive | ✅ Trade |
| 07:00 | 1,037 | 61.2 | Positive | ✅ London Open |
| 08:00 | 1,097 | 59.4 | Positive | ✅ Trade |
| 09:00 | 916 | 59.5 | Positive | ✅ Trade |
| 10:00 | 676 | 60.8 | Positive | ✅ Trade |
| 11:00 | 293 | 60.4 | Positive | ✅ Trade |
| 12:00 | 198 | 59.6 | Neutral | ✅ Trade |
| **13:00** | 157 | **45.2** | Negative | ⚠️ **AVOID** |
| 14:00 | 152 | 60.5 | Positive | ✅ Trade |
| 15:00 | 108 | 53.7 | Weak | ⚠️ Caution |
| 16:00 | 194 | 52.6 | Weak | ⚠️ Caution |
| 17:00 | 471 | 62.6 | Positive | ✅ Trade |
| 18:00 | 288 | 60.4 | Positive | ✅ Trade |
| 19:00 | 217 | 63.6 | Positive | ✅ Trade |
| 20:00 | 234 | 59.0 | Neutral | ✅ Trade |
| 21:00 | 189 | 60.3 | Positive | ✅ Trade |
| 22:00 | 200 | 57.5 | Neutral | ✅ Trade |
| **23:00** | 444 | **49.1** | Negative | ⚠️ **AVOID** |

### Trading Hour Recommendations
- **Best Hours**: 02:00, 07:00, 17:00, 19:00 (TP% > 61%)
- **Avoid**: 13:00 UTC (45.2% TP), 23:00 UTC (49.1% TP)

---

## 5. Spread Analysis

| Window | Spread Ratio (Entry/Baseline) | Status |
|--------|-------------------------------|--------|
| 2019 H1 | 1.12x | ✅ Normal |
| 2019 H2 | 1.40x | ✅ Normal |
| 2020 H1 | 1.26x | ✅ Normal |
| 2020 H2 | 1.23x | ✅ Normal |
| 2021 H1 | 1.16x | ✅ Normal |
| 2021 H2 | 1.04x | ✅ Tight |
| 2022 H1 | 1.35x | ✅ Normal |
| 2022 H2 | 1.46x | ✅ Normal |
| 2023 H1 | 2.18x | ⚠️ Wide |
| 2023 H2 | 2.17x | ⚠️ Wide |
| 2024 H1 | 2.22x | ⚠️ Wide |
| 2024 H2 | 1.69x | ✅ Normal |
| 2025 H1 | 1.55x | ✅ Normal |

### Observations
- 2023-2024: Higher spread ratios correlate with market uncertainty (Fed pivot speculation)
- Strategy still profitable despite wider spreads
- **AUDNZD flagged** for exclusion (15.86x ratio in detailed analysis)

---

## 6. Per-Pair Attribution (Sample)

Based on feature importance analysis:
- **Most Traded**: USDJPY, EURUSD, GBPUSD (high volatility pairs)
- **Symbol Feature Rank**: 2nd most important (after vol_24h)
- **Implication**: Pair-specific behavior is being learned

---

## 7. Verdict & Recommendations

### ✅ PASSED

| Criterion | Target | Actual | Status |
|-----------|--------|--------|--------|
| All windows positive | Yes | Yes (13/13) | ✅ |
| Average TP% | >55% | 61.0% | ✅ |
| Total PnL | >10,000 bps | +42,035 bps | ✅ |
| Max DD per window | <2,000 bps | 1,604 bps | ✅ |

### Production Recommendations

1. **Hour Filter**: Skip trades at 13:00 and 23:00 UTC
2. **Pair Exclusion**: Remove AUDNZD (data quality concern)
3. **Spread Filter**: Consider skipping trades when spread > 2.5x baseline
4. **Retraining**: Update model every 6 months with latest data

---

## 8. Files

| File | Purpose |
|------|---------|
| `src/strategy/titan.py` | Production strategy implementation |
| `src/analysis/wfo_titan.py` | WFO validation script |
| `models/titan_lgb.txt` | Trained LightGBM model |
| `data/ml/features_ohlc/` | OHLC feature files |
| `data/ml/features_micro/` | Microstructure feature files |

---

## 9. Timeframe Comparison (15m vs 1H)

Tested both 15-minute and 1-hour bars with pair exclusions (USDCHF, EURCHF, AUDNZD):

| Metric | **15m Bars** | **1H Bars** | 1H Improvement |
|--------|--------------|-------------|----------------|
| Signals | 2,144 | 549 | -74% |
| Net PnL | +25,466 | +7,876 | -69% |
| Max DD | 1,547 | **276** | **-82%** |
| Max Concurrent | 111 | **21** | **-81%** |
| Avg Concurrent | 23.0 | **6.1** | **-73%** |

**Recommendation**: For production with realistic capital constraints, **1H bars** is preferred due to dramatically lower drawdown and manageable concurrent positions.

---

## 10. Feature Engineering Update (24h Lags)

Adding lagged features up to 24 hours (1-day lookback) yielded a massive performance boost by capturing daily session cycles.

| Model | AUC | Net PnL (2024-25) | Improvement |
|-------|-----|-------------------|-------------|
| Baseline | 0.7502 | +24,102 | -- |
| With 12h Lags | 0.7503 | +32,370 | +34% |
| **With 24h Lags** | **0.7501** | **+34,430** | **+43%** 🚀 |

### Top Predictive Features
1. `pair_id`
2. `hour`
3. **`vol_24h_lag96`** (Volatility exactly 24h ago)
4. `dist_sma200`
5. `dow`

The model effectively compares **current market conditions to the same time yesterday**, identifying regime shifts within specific sessions (e.g., Tokyo vs Yesterday's Tokyo). This logic has been verified via leakage audit to be **real alpha**.

---

## 11. Reproducibility & Scripts

To reproduce these results or deploy the strategy, use the following scripts:

### A. Walk-Forward Optimization (The Engine)
**Script**: `src/analysis/wfo_titan.py`
*   **Purpose**: Runs the full 7-year WFO simulation (Train -> Predict -> Simulate).
*   **Key Logic**:
    *   Generates features (including 24h lags).
    *   Trains LightGBM on expanding windows.
    *   Simulates tick-level execution with TP/SL/Timeout.
*   **Usage**: `python3 src/analysis/wfo_titan.py`

### B. Production Strategy (Live)
**Script**: `src/strategy/titan.py`
*   **Purpose**: The blueprint for live execution (Oanda/Interactive Brokers).
*   **Logic**: Implements the exact feature generation and inference logic validated in WFO.
*   **Config**: `prob > 0.7`, `TP +20`, `SL -30`, `Timeout 4h`.

### C. Concurrency Analysis
**Script**: `src/analysis/trade_concurrency.py`
*   **Purpose**: Analyzes portfolio risk (Max Concurrent Positions).
*   **Usage**: Helps determine capital allocation per trade (e.g., if Max Concurrent = 20, allocate 5% per trade).

### D. Leakage Audit
**Script**: `src/audit/lag_leakage.py` (Ephemeral/Audit)
*   **Purpose**: Verified that the massive alpha from `vol_24h_lag96` was real and not a lookahead bug.
