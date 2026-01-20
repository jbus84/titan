# Titan V2: Technical Specification & Recreation Guide
**Version**: 2.2 (Final Release)
**Branch**: `feat/production-api`
**Date**: January 20, 2026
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

### 2.1 Component Flow
The system operates as a **Model-as-a-Service (MaaS)** architecture.
1.  **Titan Forge (`src/forge`)**: Automates training, validation, and artifacts generation.
2.  **Titan API (`src/api`)**: Serves the generated models via High-Performance FastAPI.
3.  **Titan Client (`src/client`)**: Polls market data and executes trades via the API.

### 2.2 Data Pipeline
The strategy relies on **1-Second Tick Data**.
1.  **Source**: Histdata or Databento (Tick Level).
2.  **Storage**: Parquet files in `data/tick/<pair_lowercase>/`.
3.  **Feature Generation**:
    *   Tick data is aggregated to **15-minute OHLC bars**.
    *   Features are engineered using `src/api/features.py`.
    *   **Key Features**: `vol_1h`, `roc_4h`, `rsi_14`, `dist_sma50`.

### 2.3 Model Architecture
*   **Type**: **LightGBM Classifier** (`LGBMClassifier`).
*   **Objective**: Binary Classification.
*   **Training Window**: 2019-2024 (Rolling WFO validation performed).
*   **Targets (Symmetric Alignment)**:
    *   **Buy Model**: Label = 1 if `Future_High_16bars > Entry + 10bps`.
    *   **Sell Model**: Label = 1 if `Future_Low_16bars < Entry - 10bps`.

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

### 3.2 News Filter (`src/ftmo/news_filter.py`)
*   **Hard Block**: Prevents trading during:
    *   Non-Farm Payrolls (NFP)
    *   CPI Releases
    *   FOMC Meetings/Minutes
*   **Buffer**: 30 Minutes before and after event.
*   **API Integration**: The `/predict` endpoint returns `news_restricted: true` during these windows.

---

## 4. Titan Forge (Automated Operations)

### 4.1 Retraining Pipeline
Run `python -m src.forge.pipeline` to execute the full lifecycle:
1.  **Ingest**: Load latest data from `data/tick`.
2.  **Train**: Retrain models on History + New Data.
3.  **Validate**: Compare New Model vs Production Model (Win Rate & Volume check).
4.  **Report**: Generate MRM Report with **API Parity Verification**.
5.  **Promote**: If Valid, update `models/prod_*.joblib`.

### 4.2 Model Risk Management (MRM)
Every retraining run generates a comprehensive report in `models/reports/` containing:
*   **Defensive PnL**: Naked vs Time-Exit performance.
*   **Drift Analysis**: PSI (Population Stability Index).
*   **API Parity**: Verifies that the Serving Layer matches the Offline Model exactly.

---

## 5. Deployment Guide

### 5.1 Docker Deployment (Recommended)
The strategy is containerized for stability.
```bash
# Build
docker-compose build

# Run API Service (Background)
docker-compose up -d titan-api

# Run Live Trader (Foreground)
docker-compose up titan-trader
```

### 5.2 API Documentation
Once running, access the interactive Swagger UI at:
*   `http://localhost:8000/docs`

---

## 6. Configuration Reference
*   **`src/config.py`**: The "Brain" (Targets, TP/SL, Models).
*   **`src/ftmo/ftmo_config.py`**: The "Bodyguard" (Risk Limits, Lot Sizes).
*   **`data/news_calendar_2025.csv`**: The "Schedule" (Restricted Times).

---
**Verified By**: Titan Red Team
**Status**: PRODUCTION READY
