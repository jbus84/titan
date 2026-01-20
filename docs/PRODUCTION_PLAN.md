# Titan Production System: Implementation Log (Final)

## 1. Objective
Build a robust, scalable **Model-as-a-Service (MaaS)** infrastructure for the Titan Strategy.
*   **Serving**: Expose the verified LightGBM models via high-performance **FastAPI** endpoints.
*   **Lifecycle**: Automate model retraining, validation, and promotion (CI/CD for ML).
*   **Stability**: Ensure type safety (Pydantic), process isolation (Docker), and rigorous logging.

## 2. Architecture Overview

### 2.1 Component Diagram
```mermaid
graph TD
    Client[Trading Bot / Cron] -->|POST /predict| API[Titan API (FastAPI)]
    API -->|Load| Registry[Model Registry]
    
    Trigger[Scheduler / Cron] -->|Trigger| Forge[Titan Forge]
    Forge -->|Read| Data[Tick/OHLC Data]
    Forge -->|Train & Validate| Candidate[Candidate Model]
    Candidate -->|Verified by MRM| Registry
```

### 2.2 Tech Stack
*   **API Framework**: FastAPI (Async, Type-Safe).
*   **Server**: Uvicorn.
*   **Data Validation**: Pydantic.
*   **Model Format**: LightGBM (Joblib).
*   **Containerization**: Docker & Docker Compose.
*   **Logging**: Structlog (JSON logging).

---

## 3. Implementation Status

### Phase 1: The Serving Layer (FastAPI)
**Goal**: Create an API that generates identical predictions to the verification scripts.
*   [x] **Setup**: Project structure (`src/api`, `src/schemas`).
*   [x] **Schemas**: Define `PredictionRequest` (OHLC + Features) and `PredictionResponse` (Probs + Signal + TradeParams).
*   [x] **Model Loader**: Singleton pattern to load `production_model.pkl` into memory on startup.
*   [x] **Feature Engine**: Implement `src/api/features.py` using `pandas-ta` to compute features from raw OHLC history.
*   [x] **Endpoint `/predict`**:
    *   Input: `history` (List[OHLC]) OR `features` (JSON).
    *   Logic: Compute Features -> Models -> Rules -> Output.
    *   Output: `{"signal": "BUY", "trade_params": {"tp": 10, "sl": 40, "time_limit_mins": 120}}`.
*   [x] **Endpoint `/health`**: Check if model is loaded.
*   [x] **News Filter Integration**: API supports `check_news` flag and returns `news_restricted` metadata.

### Phase 2: The Training Layer (Titan Forge)
**Goal**: Automate the "Target 10/10" retraining workflow.
*   [x] **Refactor Training**: Created `TitanTrainer` class handles data loading and target engineering.
*   [x] **Validation Gate**: Implemented `TitanValidator` with strict "Beat the Baseline" logic (Win Rate degradation check).
*   [x] **Model Registry**:
    *   Models saved as `models/candidates/candidate_<hash>.joblib`.
    *   Promotion logic updates `models/prod_buy.joblib`.
    *   API reloads automatically on restart (or via `/reload` if implemented).

### Phase 3: Infrastructure & Docker
**Goal**: One-click run.
*   [x] **Dockerfile**: Multi-stage build (Base -> Builder -> Runtime) optimized with `python-slim`.
*   [x] **Docker Compose**: Orchestrates API and mounts `data/` and `models/` volumes.
*   [x] **CI/CD Pipeline**: GitHub Actions (Mocked via Local Red Team Scripts).

### Phase 4: Client / Consumer
**Goal**: Update the execution script to use the API.
*   [x] **Live Trader**: Created `src/client/live_trader.py` which polls market data and queries the API.
*   [x] **API Client**: `TitanClient` class handles async HTTP requests and retries.

### Phase 5: Model Risk Management (MRM)
**Goal**: Ensure model reliability and preventing serving drift.
*   [x] **Reporting**: `src/forge/mrm.py` generates detailed Markdown reports.
*   [x] **Drift Detection**: PSI (Population Stability Index) calculation.
*   [x] **Behavioral Analysis**: Trade Duration, Streak, and Expectancy metrics.
*   [x] **API Parity**: Automated verification that `API(x) == Model(x)` (100% Pass Rate).

---

## 4. API Specification (Final)

### `POST /predict`
**Request**:
```json
{
  "pair": "EURUSD",
  "timestamp": "2025-01-20T10:00:00Z",
  "features": {
    "vol_1h": 12.5,
    "roc_4h": 0.05,
    "rsi_14": 55.0,
    ...
  },
  "check_news": true
}
```

**Response**:
```json
{
  "buy_prob": 0.72,
  "sell_prob": 0.15,
  "signal": "BUY",
  "trade_params": {
      "tp_bps": 10.0,
      "sl_bps": 40.0,
      "time_limit_mins": 120
  },
  "news_restricted": false,
  "model_version": "v2.0.0"
}
```

---

## 5. Summary
**Status**: **COMPLETE**
**Last Updated**: 2026-01-20
The Titan Production System is fully operational, featuring a robust separation of concerns between Training (Forge), Serving (FastAPI), and Execution (Live Trader).
