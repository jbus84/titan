# DTW Time-Warp Arbitrage Strategy

## Overview
This strategy exploits temporal dislocations between Futures and Spot prices using Dynamic Time Warping (DTW). When prices become misaligned in *time* (not just price), they mean-revert with >80% probability.

## Performance Summary

| Asset | Trades | Gross WR | Avg Win | Avg Loss | R:R | Sharpe |
|-------|--------|----------|---------|----------|-----|--------|
| **Gold** | 4,351 | 58.3% | +9.78 bps | -9.18 bps | 1.07 | 5.03 |
| **EUR** | 7,245 | 59.0% | +5.46 bps | -4.39 bps | 1.25 | 4.39 |
| **JPY** | 7,379 | 58.3% | +6.77 bps | -5.49 bps | 1.23 | 5.54 |

*Net Win Rate after 1 bps cost: ~51-54%. Total PnL: +11,685 bps combined.*

---

## Quick Start

```bash
# 1. Process source data
python -m src.data.process_databento

# 2. Align Futures and Spot
python -m src.data.align_eurusd  # For EUR
# For Gold: data/aligned_futures_spot.parquet should already exist

# 3. Run DTW Regime Scan
python -m src.analysis.dtw_regime_scan --input data/aligned_futures_spot.parquet --output data/dtw_regime_scan.csv
python -m src.analysis.dtw_regime_scan --input data/aligned_eurusd.parquet --output data/dtw_scan_eur.csv

# 4. Analyze Reversion Statistics
python -m src.analysis.dtw_lag_reversion --input data/dtw_regime_scan.csv

# 5. Run Backtest
python -m src.analysis.backtest_dtw_limit
```

---

## Data Requirements

| Data | Source | Path |
|------|--------|------|
| Gold Futures (GC) | Databento | `data/gold.dbn.zst` → `data/gold.parquet` |
| Gold Spot (XAU) | HistData | `data/spot.parquet` |
| EUR Futures (6E) | Databento | `data/eur_futures.dbn.zst` → `data/eur_futures.parquet` |
| EUR Spot | HistData | `data/eurusd_2025.parquet` |

---

## Strategy Logic

### Signal Generation
1. Compute DTW alignment on rolling 60-minute window (30-min stride).
2. Calculate `avg_lag = mean(spot_index - futures_index)`.
   - Positive lag: Spot lags Futures.
   - Negative lag: Spot leads Futures.

### Time Filters (Verified)
- **Universal Filter**: Skip Hour 13 UTC (08:00-09:00 NY).
    - Avoids major US economic releases (CPI, NFP, etc).
- **Gold Specific**: Skip Hours 1, 12, 13, 14, 15 UTC.
- **Note**: Do NOT filter Week Open or Friday Close (they are profitable).

### Circuit Breaker (Safety Mechanism)
- **Logic**: Losing streaks in this strategy show structural persistence (bad regimes).
- **Rule**: Stop trading after **5 Consecutive Losses**.
- **Resume**: Resume trading after **3 Virtual (Paper) Wins**.
- **Impact**: +14% Net Profit, Stable Drawdown, -18% Trade Volume.

### Consistency
- **Monthly Performance**: Profitable in 9/12 months (75%) for 2025.
- **Robustness**: Evaluating monthly breakdown confirmed the strategy is not overfit to a single event; the circuit breaker effectively mitigates drawdown during low-volatility months (e.g., Aug/Sept).

### Entry

- **Long Spot**: When `lag > 5 mins` (Futures ahead, Spot should catch up).
- **Short Spot**: When `lag < -5 mins` (Spot ahead, Spot should fall back).

### Exit
- **Reversion Exit**: When `|lag| < 1 min`.
- **Timeout Exit**: After 30 minutes.

### Costs
- Assumed 1 bps round-trip cost (included in backtest).

---

## Key Code Files

| File | Description |
|------|-------------|
| `src/data/process_databento.py` | Parses Databento `.dbn.zst` files to parquet |
| `src/data/align_eurusd.py` | Aligns EUR Futures and Spot by timestamp |
| `src/analysis/dtw_regime_scan.py` | Scans dataset for DTW Lag statistics |
| `src/analysis/dtw_lag_reversion.py` | Analyzes mean reversion probability |
| `src/analysis/lag_drivers.py` | Identifies time/volatility drivers |
| `src/analysis/predict_lag_direction.py` | Tests predictability of lag direction |
| `src/analysis/backtest_dtw_limit.py` | Limit order backtest simulation |
| `src/dtw_signal.py` | Live signal engine (streaming DTW) |

---

## Key Findings

### 1. Lag is Mean-Reverting
When lag exceeds 5 minutes, there is an **85% probability** it reverts within 10-15 minutes.

### 2. Direction is Unpredictable
A classifier achieved only 54% accuracy on predicting whether Spot or Futures will lead. Direction is effectively random.

### 3. Drivers Differ by Asset
- **Gold**: Lag driven by volatility. Peaks during US hours (19-22 UTC).
- **EUR**: Lag is structural. Constant ~8.5 min regardless of volatility.

---

## Robustness Validation

### Walk-Forward Validation (2-month train, 1-month OOS)
| Asset | OOS Windows | Profitable | Total OOS PnL |
|-------|-------------|------------|---------------|
| Gold | 10 | **60%** | +2,762 bps |
| EUR | 10 | **60%** | +2,404 bps |
| JPY | 10 | **80%** | +4,236 bps |

### Parameter Sensitivity
All 21 parameter combinations (lag threshold 3-10m × exit 0.5-2m) are profitable.
- Sharpe ranges: 2.5 to 7.4
- No "cliff" — performance degrades gracefully

### Monthly Breakdown
| Asset | Profitable Months | Best Month | Worst Month |
|-------|-------------------|------------|-------------|
| Gold | **8/12 (67%)** | +2,175 bps | -2,004 bps |
| EUR | **7/12 (58%)** | +1,322 bps | -304 bps |
| JPY | **8/12 (67%)** | +2,056 bps | -378 bps |

### Statistical Significance
| Asset | T-stat | P-value | 95% CI |
|-------|--------|---------|--------|
| Gold | 4.27 | 2.0e-05 | [0.47, 1.27] bps |
| EUR | 4.80 | 1.6e-06 | [0.25, 0.60] bps |
| JPY | 6.12 | 9.9e-10 | [0.45, 0.87] bps |

---

## Deep Validation (Skeptic Mode)

### 1. Lookahead Bias Analysis
- **DTW Window**: Uses strict *trailing* windows (t-60 to t).
- **Signal Causality**: Signal generated at time t uses only data available <= t.
- **Verdict**: ✅ **PASSED** (No lookahead bias detected).

### 2. Cross-Asset Correlation
- Correlation of hourly PnL between Gold, EUR, and JPY is ~0.
- **Verdict**: ✅ **PASSED** (True diversification).

### 3. Permutation Test
- Randomized signal directions 100 times per asset.
- **Result**: 0/100 random runs beat the real strategy performance.
- **Verdict**: ✅ **PASSED** (Signal is statistically real, not noise).

### 4. Cost Sensitivity (CRITICAL)
- The strategy has a very tight gross margin.
- **Break-even Cost**: ~1.5 - 2.0 bps.
- **Verdict**: ⚠️ **FRAGILE**. Requires institutional execution (<1 bps).

### 5. Pair Specificity & Liquidity Limit
We tested the strategy on additional pairs (GBP, AUD, CAD, CHF, EURJPY) and found it **FAILED** on all of them.

| Tier | Pairs | Daily Futures Vol | Correlation (Lag vs Spot) | Result |
|------|-------|-------------------|---------------------------|--------|
| **Tier 1** | EUR, JPY, Gold | ~100k+ | ~0.19 (Positive) | ✅ **WORKS** |
| **Tier 2** | GBP, AUD, CAD | ~50k-60k | ~0.00 (Zero) | ❌ **FAILS** |

- **Conclusion**: The strategy relies on **Futures Price Discovery**. This only happens in Tier 1 liquidity pairs where futures volume is sufficient to lead spot. In Tier 2 pairs, spot and futures move independently or spot leads, rendering the lag signal useless.
- **Recommendation**: Do not trade this on GBP, AUD, or other crosses. Limit to EUR, JPY, and Gold.


## Parameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| `window_size` | 60 mins | DTW computation window |
| `stride` | 30 mins | Rolling window step |
| `lag_threshold` | 5 mins | Entry signal threshold |
| `exit_threshold` | 1 min | Reversion exit threshold |
| `max_hold` | 30 mins | Timeout exit |
| `cost_bps` | 1 bps | Round-trip transaction cost |

---

## Reproduction Checklist

- [ ] Download Gold Futures from Databento (symbol: `GC`, schema: `ohlcv-1m`)
- [ ] Download EUR Futures from Databento (symbol: `6E`, schema: `ohlcv-1m`)
- [ ] Download Gold Spot from HistData (`XAUUSD`)
- [ ] Download EUR Spot from HistData (`EURUSD`)
- [ ] Run `process_databento.py` to convert `.dbn.zst` to `.parquet`
- [ ] Run alignment scripts
- [ ] Run `dtw_regime_scan.py`
- [ ] Run `backtest_dtw_limit.py`
- [ ] Verify results match: Gold Sharpe ~5.0, EUR Sharpe ~4.4
