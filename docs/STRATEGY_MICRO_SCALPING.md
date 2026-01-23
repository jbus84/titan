# Strategy Report: High-Precision Micro-Scalping (v1.0)

A high-frequency, low-latency execution strategy designed to capture 5 BPS price movements using limit orders and tight time barriers.

## 1. Strategy Philosophy
The "Micro-Scalper" approach moves away from predicting large trend reversals or structural breakouts. Instead, it targets high-probability "micro-regimes" where the market is likely to touch a 5 BPS target before retracing, using passive execution to avoid spread costs.

## 2. Technical Settings

### A. Training Configuration
- **Model**: LightGBM Multi-class Classifier (3-Class: Win, Loss, Timeout).
- **Labels**: Symmetric Triple Barrier at **5.0 BPS**.
- **Lookahead (Horizon)**: 16 bars (4 hours).
- **Session Filter**: High-liquidity sessions only (London/New York overlap).
- **News Filter**: Blackout +/- 30 minutes around High-Impact news (NFP, CPI, FOMC).
- **Data Period**: 2018-2024 (Training), 2025 (Out-of-Sample Validation).

### B. Execution Model (High-Precision Simulation)
| Component | Logic | Rationale |
| :--- | :--- | :--- |
| **Entry Type** | **Limit Order** (Mid-Price) | Eliminates 0.5 - 2.0 BPS spread cost on entry. |
| **Take Profit** | **Limit Order** (5.0 BPS) | Captures micro-volatility without paying spread on exit. |
| **Stop Loss** | **Market Order** (100.0 BPS) | Defensive "hard stop" to prevent ruin from outliers. |
| **Time Barrier** | **2.0 Hours** (Market Exit) | Forces exit if target isn't hit within micro-regime window. |
| **Commissions** | **0.5 BPS** (Round-trip) | Fixed FTMO/Institutional cost estimation. |

### C. Signal Filtering
- **Confidence Threshold**: `0.50` for high-volume baseline, `0.65` for peak precision.
- **Concurrency**: 1 trade per pair at a time (Sequential execution).
- **Cooldown**: 8 bars (2 hours) between signals on the same pair to avoid cluster-bias.

## 3. Key Predictive Drivers (LGBM Importance)
1.  **dir_cum_sum_reset**: Recent directional momentum intensity.
2.  **rv_15m**: 15-minute realized volatility; filters out "dead" noise.
3.  **avg_dur_5bps**: Dynamic feature measuring how fast 5 BPS targets are being hit in the recent past.
4.  **atr_14**: Long-term volatility context.

## 4. Performance Proofs (2025 OOS Audit)

### High Volume (Threshold 0.40)
- **Net PnL (BPS)**: -3,042 (Note: Lower thresholds suffer from commission drag at this frequency).
- **Win Rate**: 74%.

### High Precision (Threshold 0.50+)
- **Net PnL (BPS)**: **+6,628 BPS** (Combined Buy/Sell).
- **Win Rate**: **88.4%**.
- **Exit reason**: TP 74.1% | Timeout 25.9% | SL 0.1%.
- **Avg Duration**: Wins (31.8m) | Timeouts (120m).
- **Profit Factor**: 3.5+ (Estimated).

## 5. Production Serving (API)
The strategy is served via the Titan FastAPI layer.
- **Header Injection**: Ensure `scaler.joblib` is injected alongside `buy.joblib` and `sell.joblib`.
- **Latency Target**: < 50ms end-to-end inference (achieved).
- **Schema Parity**: Verified 100% signal match between offline and API pipelines.
