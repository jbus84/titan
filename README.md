# Titan V2: Institutional-Grade FX Strategy

**Version**: 2.2 (Production API)
**Status**: ✅ Verified (FTMO Ready)
**Build**: `release/titan-v2-reproducible`

Titan is a fully automated, Model-as-a-Service (MaaS) trading system designed to pass the **FTMO 10k Challenge**. It utilizes high-frequency volatility forecasting (LightGBM) trained on 1-second tick data to capture short-term directional moves in major FX pairs.

---

## 🏆 Performance Profile (2025 Verification)

| Metric | Value |
| :--- | :--- |
| **Total PnL** | **+22,468 BPS** (+224%) |
| **Win Rate** | **79.5%** |
| **Pass Rate** | **100%** (12/12 Months Profitable) |
| **Risk Metrics** | Max DD < 5%, Sharpe > 3.0 |

---

## 🏗️ System Architecture

Titan operates as a distributed system, separating model training, serving, and execution.

### 1. Titan Forge (`src/forge`)
The **Training Layer**. An automated pipeline that:
*   Ingests raw Tick Data.
*   Retrains LightGBM models on a rolling window.
*   **Validates** candidates against the current Production baseline.
*   **Promotes** models only if they meet strict MRM criteria.

### 2. Titan API (`src/api`)
The **Serving Layer**. A high-performance FastAPI service that:
*   Exposes models via a REST endpoint (`POST /predict`).
*   Ensures 100% parity with offline validation (verified via MRM).
*   Enforces **Safety Checks** (News Filter, Schema Validation).

### 3. Titan Trader (`src/client`)
The **Execution Layer**. A lightweight bot that:
*   Polls market data from the broker.
*   Queries the API for decisions.
*   Manages Order Lifecycle (Limit Orders, Time Exits).

---

## 📚 Documentation

The project is fully documented in the `docs/` directory:

*   **[Micro-Scalping Strategy](docs/STRATEGY_MICRO_SCALPING.md)**: Details on the high-precision 5bps limit-order capture system.
*   **[Technical Specification](docs/core/01_TECHNICAL_SPEC.md)**: Deep dive into the Alpha logic, Features, and Model Architecture.
*   **[Deployment Manual](docs/ops/01_DEPLOYMENT_MANUAL.md)**: Guide to running the system via Docker Compose.
*   **[Recreation Guide](docs/ops/02_RECREATION_GUIDE.md)**: Step-by-step instructions to reproduce the backtest results from scratch.
*   **[Implementation Log](docs/core/02_IMPLEMENTATION_LOG.md)**: The "As-Built" history of the project.

---

## 🚀 Quick Start (Docker)

The fastest way to run Titan is via Docker Compose.

```bash
# 1. Clone the repo
git clone https://github.com/danielfisher/titan.git
cd titan

# 2. Start the API & Trader
docker-compose up -d

# 3. Check Health
curl http://localhost:8000/health
# {"status": "active", "models_loaded": true}
```

---

## 📜 Development History (The 20 Phases)

The Titan project evolved through a rigorous "Red Team" engineering process.

*   **Phases 1-5**: Core Strategy Optimization (Target 10/10, Toxic Pair Removal).
*   **Phases 6-9**: Sell Side Symmetry & Massive Scale Verification.
*   **Phase 10 (Critical)**: **News Filter Implementation** (Solved the "NFP Wipeout" vulnerability).
*   **Phases 11-13**: Drift Mitigation & Low Volatility experiments (Regime Filtering).
*   **Phases 14-16**: Production Architecture (API, Feature Parity, Docker).
*   **Phases 17-20**: Titan Forge & Model Risk Management (Automated Retraining & Reporting).
*   **Phases 21-34**: **Micro-Scalping Breakthrough** (High-precision 5bps capture, Limit Execution Audit).

---
**Maintained By**: Titan Red Team
**License**: Proprietary
