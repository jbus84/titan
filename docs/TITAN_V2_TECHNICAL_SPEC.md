# Titan V2: Technical Specification & Recreation Guide
**Version**: 2.0 (Verified Release)
**Branch**: `release/titan-v2-reproducible`
**Date**: January 19, 2026
**Author**: Titan Red Team (Daniel Fisher)

---

## 1. Executive Summary
Titan V2 is a **High-Frequency Directional Forecasting Strategy** designed specifically for the **FTMO 10k Challenge**. It utilizes LightGBM classifiers trained on high-resolution tick data (aggregated to 15m bars) to predict short-term price excursions (>10 bps).

### Performance Profile (2025 Verification)
*   **Total PnL**: **+22,468 BPS** (+224%)
*   **Trade Volume**: 10,461 Trades (filtered for concurrency).
*   **Win Rate**: **79.5%** (Buy: 80.2%, Sell: 78.8%).
*   **Mean Win**: +9.4 bps.
*   **Mean Loss**: -26.0 bps (Reduced from -40bps SL by Time Exits).
*   **Monthly Consistency**: 12/12 Profitable Months (100%).

---

## 2. System Architecture

### 2.1 Data Pipeline
The strategy relies on **1-Second Tick Data**.
1.  **Source**: Histdata or Databento (Tick Level).
2.  **Storage**: Parquet files in `data/tick/<pair_lowercase>/`.
3.  **Feature Generation**:
    *   Tick data is aggregated to **15-minute OHLC bars**.
    *   Features are engineered using `src/features/`.
    *   **Key Features**: `vol_1h`, `roc_4h`, `rsi_14`, `dist_sma50`.

### 2.2 Model Architecture
*   **Type**: **LightGBM Classifier** (`LGBMClassifier`).
*   **Objective**: Binary Classification.
*   **Training Window**: 2019-2024 (Rolling WFO validation performed).
*   **Targets (Symmetric Alignment)**:
    *   **Buy Model**: Label = 1 if `Future_High_16bars > Entry + 10bps`.
    *   **Sell Model**: Label = 1 if `Future_Low_16bars < Entry - 10bps`.

### 2.3 Signal Generation (`src/ftmo/gen_ftmo_signals.py`)
1.  **Ingest**: Load latest market data.
2.  **Filter (News)**: Check `src/ftmo/news_filter.py`. If NFP/CPI/FOMC within +/- 30m, **ABORT**.
3.  **Predict**: Run LightGBM Models.
4.  **Threshold**:
    *   If `Prob_Buy > 0.65` -> **BUY SIGNAL**.
    *   If `Prob_Sell > 0.65` -> **SELL SIGNAL**.
5.  **Concurrency Check**: Ensure no active trade on the same pair (`MAX_OPEN_TRADES=1` per pair).

---

## 3. Risk Management Logic
Defined in `src/ftmo/ftmo_config.py` and `src/config.py`.

### 3.1 Trade Parameters
*   **Take Profit (TP)**: **10 bps** (~10 pips).
    *   *Logic*: Matches the model's training target perfectly ("Ask for exactly what you trained for").
*   **Stop Loss (SL)**: **40 bps** (~40 pips).
    *   *Logic*: Provides room for volatility.
*   **Time Exit**: **120 Minutes** (8 Bars).
    *   *Critical Edge*: If TP is not hit within 2 hours, close at market. This reduces Average Loss from -40bps to -26bps.

### 3.2 Sizing & Limits
*   **Lot Size**: **0.05 Lots** per trade (Fixed).
    *   *Risk per Trade*: ~$20 (on Loss).
*   **Max Exposure**: **2.5 Lots** Total (50 Trades Max).
    *   *Margin Usage*: ~$8,333 (leaving $1,600 buffer).
*   **Daily Loss Limit**: Naturally capped by sizing and high win rate.

### 3.3 News Filter (`src/ftmo/news_filter.py`)
*   **Hard Block**: Prevents trading during:
    *   Non-Farm Payrolls (NFP)
    *   CPI Releases
    *   FOMC Meetings/Minutes
*   **Buffer**: 30 Minutes before and after event.

---

## 4. Recreation Guide (Build from Scratch)

### Step 1: Clone and Install
```bash
git clone https://github.com/danielfisher/titan.git
cd titan
git checkout release/titan-v2-reproducible
pipenv install --dev
```

### Step 2: Data Setup
Ensure your data structure matches:
```
data/
├── ml/features_ohlc/       # Generated Feature Parquets
└── tick/                   # Raw tick data (e.g. data/tick/eurusd/...)
```

### Step 3: Verify Strategy Logic
Run the **Red Team Verification Script** to reproduce the PnL tables:
```bash
python3 src/red_team/verify_concurrency_split.py
```
*Expected Result*: returns `TOTAL REALISTIC PnL: ~22,468 BPS`.

### Step 4: Docker Deployment
The strategy is containerized for stability.
```bash
# Build
docker-compose build

# Run Signal Generator (Dry Run)
docker-compose run --rm titan-trader python3 src/ftmo/gen_ftmo_signals.py
```

---

## 5. Configuration Reference
*   **`src/config.py`**: The "Brain" (Targets, TP/SL, Models).
*   **`src/ftmo/ftmo_config.py`**: The "Bodyguard" (Risk Limits, Lot Sizes).
*   **`src/ftmo/news_calendar_2025.csv`**: The "Schedule" (Restricted Times).

---
**Verified By**: Titan Red Team
**Status**: PRODUCTION READY
