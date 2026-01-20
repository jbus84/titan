# Titan Strategy V2: The Recreation Guide
**Version**: 2.2 (API Production Release)
**Branch**: `feat/production-api`
**Date**: January 2026

This guide provides a complete, step-by-step procedure to **recreate, verify, and deploy** the Titan trading strategy. It synthesizes months of research, Red Team auditing, and optimization into a single executable manual.

---

## 1. System Requirements
*   **OS**: Linux (Ubuntu 22.04 recommended) or macOS.
*   **Python**: 3.10 or higher.
*   **Memory**: 16GB RAM minimum.
*   **Disk**: 100GB SSD (Tick data is heavy).
*   **Environment**: Docker & Docker Compose (Critical).

### 1.1 Installation
```bash
# Clone the repository
git clone https://github.com/danielfisher/titan.git
cd titan

# Checkout the Release Branch
git checkout feat/production-api

# Install Dependencies (Local Dev only)
pipenv install --dev
pipenv shell
```

---

## 2. Data Strategy (The "Fuel")
The strategy utilizes **1-Second Tick Data** for precise backtesting and simulation.

### 2.1 Directory Structure
Place your Histdata or Databento parquet files in the following structure:
```
data/
├── ml/
│   └── features_ohlc/       # Feature Engineering Output (.parquet)
├── tick/
│   ├── eurusd/              # Tick data folders (must be lowercase)
│   │   ├── eurusd_202501_ticks.parquet
│   │   └── ...
└── news_calendar_2025.csv   # Critical for News Filter
```

---

## 3. The "Holy Trinity" Configuration
Three configuration files control the strategy. They have been synchronized to the **Target 10/10** specification.

### 3.1 Root Config (`src/config.py`)
Defines the core Alpha logic.
*   `BUY_TARGET_BPS = 10.0` (Precision Alignment)
*   `SELL_TARGET_BPS = -10.0` (Symmetric)

### 3.2 FTMO Config (`src/ftmo/ftmo_config.py`)
Defines the Risk Management & Account logic.
*   `MAX_OPEN_LOTS_PER_SYMBOL = 0.05` (Optimal Lot Size)
*   `MAX_TOTAL_OPEN_LOTS = 2.5` (Margin Safety)

---

## 4. Verification (Prove It)
Before deploying, you must verify that your local setup reproduces the +22,468 BPS result.

### 4.1 Run the Verifier
This script runs the "Red Team" audit logic:
```bash
python3 src/red_team/verify_concurrency_split.py
```

**Function**:
1.  Trains LightGBM models on `data/ml/features_ohlc`.
2.  Scanning Ticks in `data/tick`.
3.  Simulates Limit Order execution (Target 10, SL 40).
4.  Apply `if entry >= next_available_time` filter.

**Expected Output**:
```
TOTAL REALISTIC PnL: ~22,468 BPS
Win Rate: ~80%
Mean Loss: ~-26 BPS (Time Exit Effect)
```

---

## 5. Deployment (Live Trading)
### 5.1 Docker Setup (Model-as-a-Service)
The strategy runs as an API service composed of a Server and a Client.

**`docker-compose.yml`**:
```bash
# Build
docker-compose build

# Run
docker-compose up -d
```

### 5.2 Consumption
*   **Titan API (`titan-api`)**: Listening on Port 8000.
*   **Titan Trader (`titan-trader`)**: Polls the API every second and connects to Broker Gateway.

### 5.3 Signal Logic (API)
The API Endpoint `POST /predict` handles all logic:
1.  Receives Market Data.
2.  Loads Models (Production Candidates).
3.  Checks **News Filter** (`src/ftmo/news_filter.py`).
4.  Predicts Buy/Sell Probabilities.
5.  Returns JSON Decision.

---

## 6. Maintenance (Titan Forge)
Automated Retraining prevents model drift.

### 6.1 Run the Forge
```bash
docker-compose run --rm titan-api python -m src.forge.pipeline
```
This will:
*   Ingest new data.
*   Retrain models.
*   Validate against Production baseline.
*   Generate MRM Report.
*   Promote if better.

---
**Status**: `VERIFIED` & `LOCKED` (V2.2)
**Maintainer**: Titan Red Team
