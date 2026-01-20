# Titan Strategy: Deployment Manual (FTMO Edition)

## 1. System Overview
Titan V2 is a **Model-as-a-Service (MaaS)** automated trading system. It consists of three primary components:
1.  **Titan API (FastAPI)**: Serves model predictions over HTTP.
2.  **Titan Trader (Client)**: Polls market data and executes trades via the API.
3.  **Titan Forge**: Automated retraining and validation pipeline.

| Component | Logic |
| :--- | :--- |
| **Model** | LightGBM Classifier (Targets: Buy +10bps, Sell -10bps) |
| **Execution** | Limit Orders (Fill Probability ~95%) |
| **Safety** | **News Filter** (+/- 30 min Blackout around NFP/CPI/FOMC) |
| **Risk** | 0.05 Lots per trade, Fixed TP (10bps), Fixed SL (40bps) |

## 2. Infrastructure Requirements
*   **OS**: Ubuntu 22.04 LTS (Recommended) or macOS.
*   **Docker**: Docker Engine 24+ and Docker Compose v2.
*   **Resources**: 16GB RAM, 100GB SSD (Tick storage).

## 3. Installation & Deployment
The entire system is containerized. No local Python installation is required (except for development).

```bash
# 1. Clone
git clone https://github.com/danielfisher/titan.git
cd titan

# 2. Build Containers
docker-compose build

# 3. Launch System
# - titan-api: Runs on port 8000
# - titan-trader: Connects to IBKR/FTMO Gateway
docker-compose up -d
```

## 4. Operational Monitoring

### Checking API Status
Visit `http://localhost:8000/docs` to see the interactive API documentation.
Or query health:
```bash
curl http://localhost:8000/health
# Response: {"status": "active", "models_loaded": true}
```

### Checking Logs
```bash
# Tail logs for all services
docker-compose logs -f

# Tail specific service
docker-compose logs -f titan-trader
```

## 5. Maintenance Procedures (Titan Forge)

### Retraining the Models
To update the models with the latest data, run the Forge pipeline inside the container:

```bash
docker-compose run --rm titan-api python -m src.forge.pipeline
```

**What happens:**
1.  Loads latest tick data.
2.  Retrains models.
3.  Validates against current Production Models (strict performance check).
4.  Generates MRM Report (`models/reports/`).
5.  **Promotes** to Production if validation passes.

### Updating News Calendar
*   **File**: `data/news_calendar_2025.csv`.
*   **Action**: Ensure this is updated monthly.
*   **Safety**: The system will **FAIL OPEN** (Trade) if the calendar is empty. **Ensure data exists.**

## 6. Troubleshooting
*   **"Connection Refused"**: Ensure `titan-api` is running (`docker ps`).
*   **Validation Failed**: If `src.forge.pipeline` fails validation, check the MRM Report. Typically due to regime change. **Do not force promotion** unless verified manually.
