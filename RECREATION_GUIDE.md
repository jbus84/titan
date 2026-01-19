# Titan Strategy V2: The Recreation Guide
**Version**: 2.0 (Target 10/10 Alignment)
**Branch**: `release/titan-v2-reproducible`
**Date**: January 2025

This guide provides a complete, step-by-step procedure to **recreate, verify, and deploy** the Titan trading strategy. It synthesizes months of research, Red Team auditing, and optimization into a single executable manual.

---

## 1. System Requirements
*   **OS**: Linux (Ubuntu 22.04 recommended) or macOS.
*   **Python**: 3.10 or higher.
*   **Memory**: 16GB RAM minimum (32GB recommended for full tick simulation).
*   **Disk**: 100GB SSD (Tick data is heavy).
*   **Environment**: Docker & Docker Compose (for deployment).

### 1.1 Installation
```bash
# Clone the repository
git clone https://github.com/danielfisher/titan.git
cd titan

# Checkout the Release Branch
git checkout release/titan-v2-reproducible

# Install Dependencies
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
│   ├── gbpusd/
│   └── ...
└── news_calendar_2025.csv   # Critical for News Filter
```

---

## 3. The "Holy Trinity" Configuration
Three configuration files control the strategy. They have been synchronized to the **Target 10/10** specification.

### 3.1 Root Config (`src/config.py`)
Defines the core Alpha logic.
*   `BUY_TARGET_BPS = 10.0` (Precision Alignment)
*   `SELL_TARGET_BPS = -10.0` (Symmetric)
*   `TIME_EXIT_BARS = 8` (120 Minutes)

### 3.2 FTMO Config (`src/ftmo/ftmo_config.py`)
Defines the Risk Management & Account logic.
*   `MAX_OPEN_LOTS_PER_SYMBOL = 0.05` (Optimal Lot Size)
*   `MAX_TOTAL_OPEN_LOTS = 2.5` (Margin Safety)
*   `INITIAL_BALANCE = 10000.0`
*   `PROFIT_TARGET = 1000.0` (10%)

### 3.3 Analysis Config (`src/analysis/titan_config.py`)
Defines simulation parameters.
*   `BUY_TP_BPS = 10.0` / `BUY_SL_BPS = 40.0`
*   `SELL_TP_BPS = -10.0` / `SELL_SL_BPS = 40.0`
*   `EXCLUDED_PAIRS = ['EURGBP', 'GBPUSD', 'EURUSD']` (Toxic Pairs)

---

## 4. Verification (Prove It)
Before deploying, you must verify that your local setup reproduces the +22,468 BPS result.

### 4.1 Run the Concurrency Check
This script trains the model from scratch, generates 60k signals, and filters them for 1-trade-per-pair overlap.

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
### 5.1 Docker Setup
The strategy runs inside a Docker container triggered by Cron.

**`docker-compose.yml`**:
```yaml
version: '3.8'
services:
  titan-trader:
    build: .
    volumes:
      - ./data:/app/data
      - ./logs:/app/logs
    environment:
      - MODE=LIVE
      - BROKER_API_KEY=${FTMO_KEY}
```

### 5.2 Cron Job (Every 15 Minutes)
```bash
*/15 * * * * cd /opt/titan && docker-compose run --rm titan-trader python3 src/ftmo/gen_ftmo_signals.py
```

### 5.3 Signal Generation Script (`src/ftmo/gen_ftmo_signals.py`)
This script:
1.  Loads latest 15m OHLC data.
2.  Computes features.
3.  Loads Models (trained via `src/train.py`).
4.  Checks **News Filter** (`src/ftmo/news_filter.py`).
    *   If News Event within +/- 30m: **ABORT**.
5.  Predicts Buy/Sell Probabilities.
6.  If `Prob > 0.65`: Sends Limit Order to Broker.

---

## 6. Critical Safety Features (Red Team Certified)
1.  **News Filter**: Hard-coded blocking of NFP/CPI/FOMC.
2.  **Time Exit**: All trades MUST have a "Time Stop" of 120 minutes enforced by the EA/Script.
3.  **Concurrency Limit**: The strategy logic naturally limits exposure, but your execution script should ensure `MAX_OPEN_TRADES=1` per pair.

## 7. Troubleshooting
*   **"0 Trades Generated"**: Check `news_calendar_2025.csv`. Check if `time.now()` is in weekend or `AVOID_HOURS` [13, 23].
*   **"Losses Higher than -40"**: Slippage on Stop Loss. Reduce Lot Size if slippage > 0.5 pips.
*   **"Performance Drift"**: Re-run `src/red_team/analyze_drift_retrained.py` monthly to check if Market Regime has shifted.

---
**Status**: `VERIFIED` & `LOCKED`
**Maintainer**: Titan Red Team
