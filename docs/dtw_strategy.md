# DTW Time-Warp Arbitrage Strategy

## Overview
This strategy exploits temporal dislocations between Futures and Spot prices using Dynamic Time Warping (DTW). When prices become misaligned in *time* (not just price), they mean-revert with >80% probability.

## Performance Summary

| Asset | Trades | Win Rate | Avg PnL | Total PnL | Sharpe |
|-------|--------|----------|---------|-----------|--------|
| **Gold (GC/XAU)** | 4,351 | 53.9% | 0.87 bps | +3,781 bps | 5.03 |
| **EUR (6E/EURUSD)** | 7,245 | 50.3% | 0.42 bps | +3,066 bps | 4.39 |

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
