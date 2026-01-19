# Titan Production System: Implementation Plan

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
    
    Trigger[Scheduler / Cron] -->|Trigger| Trainer[Titan Trainer]
    Trainer -->|Read| Data[Tick/OHLC Data]
    Trainer -->|Train & Validate| Candidate[Candidate Model]
    Candidate -->|Promote if > Baseline| Registry
```

### 2.2 Tech Stack
*   **API Framework**: FastAPI (Async, Type-Safe).
*   **Server**: Uvicorn / Gunicorn.
*   **Data Validation**: Pydantic.
*   **Model Format**: LightGBM (Joblib/Pickle).
*   **Containerization**: Docker & Docker Compose.
*   **Logging**: Structlog (JSON logging).

---

## 3. Implementation Steps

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
*   [ ] **Endpoint `/health`**: Check if model is loaded.
*   [ ] **News Filter Integration**: API should optionally check News Filter or Client handles it?
    *   *Decision*: API should be pure Model. News Filter is a "Pre-Flight" check. However, for a "Complete System", the API can offer a `/check-news` endpoint or encompass it. Let's make `/predict` allow a `check_news=True` flag.

### Phase 2: The Training Layer (Titan Forge)
**Goal**: Automate the "Target 10/10" retraining workflow.
*   [ ] **Refactor Training**: Convert `train_target_10.py` into a reusable `Trainer` class.
*   [ ] **Validation Gate**: Implement the "Beat the Baseline" logic.
    *   New model must have equal/better AUC or PnL on holdout set.
*   [ ] **Model Registry**:
    *   Save models as `models/v1`, `models/prod`.
    *   Symlink `models/prod` to the best version.
    *   API reloads if `models/prod` changes.

### Phase 3: Infrastructure & Docker
**Goal**: One-click run.
*   [ ] **Dockerfile**: Multi-stage build (Base -> Builder -> Runtime).
*   [ ] **Docker Compose**: Orchestrate API and mount data volumes.
*   [ ] **CI/CD Pipeline**: GitHub Actions to run unit tests on push.

### Phase 4: Client / consumer
**Goal**: Update the execution script to use the API.
*   [ ] **Refactor `gen_ftmo_signals.py`**:
    *   Instead of loading `.pkl` directly, call `POST http://titan-api:8000/predict`.
    *   Benefit: Decouples execution environment from ML dependencies.

---

## 4. API Specification (Draft)

### `POST /v1/predict`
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
  }
}
```

**Response**:
```json
{
  "buy_prob": 0.72,
  "sell_prob": 0.15,
  "signal": "BUY",
  "meta": {
    "model_version": "v2.0.1",
    "news_restricted": false
  }
}
```

---

## 5. Next Steps
1.  Initialize FastAPI structure.
2.  Define Pydantic Schemas.
3.  Port Model Loading logic.
