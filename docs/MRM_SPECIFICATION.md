# Titan MRM Report Specification

This document defines the structure, data sources, and analytical methodology of the Titan Model Risk Management (MRM) report. The MRM audit is the final gateway for any model before it is promoted to the production serving layer.

---

## 0. Strategy & Data Lineage
**Goal**: Contextualize the audit environment.

- **Data Scope**: Defines the "Time Domain" for training (In-Sample) and validation (Out-of-Sample/OOS). It ensures that the audit is strictly testing data the model has never seen.
- **Execution Protocol**: Definitive rules for the simulation.
    - **Limit Entry**: Assumes the bot places a limit order at the mid-price. 
    - **Passive Exits**: TP and SL are treated as limit orders where price must *touch* the target to trigger.
    - **Time Barrier**: A hard "Exit at Market" rule (typically 2-4 hours) to prevent "zombie" trades.

### 0.3 Data Integrity: Bid/Ask & OHLC
Titan utilizes dual-stream OHLC data (Bid-OHLC and Ask-OHLC) to ensure that spread friction is accounted for at every step of the development cycle.

- **Aggressive Training Labels**: 
    - **BUY** signals are trained assuming entry at the **Ask Close** and exiting at the **Bid High/Low**.
    - **SELL** signals are trained assuming entry at the **Bid Close** and exiting at the **Ask Low/High**.
    - This creates an inherent "Negative Edge" that the model must overcome to find true alpha.
- **Realistic Tick Simulation**:
    - The simulation engine uses raw tick-by-tick Bid and Ask streams.
    - **Limit Orders** are fills only when the price crosses the spread (e.g., a Buy Limit fills only when the **Bid** touches the limit price), providing a ultra-conservative estimate of fill probability.

### 0.4 Market Context: Mean Spreads
The following table provides the mean spreads observed in the 2025 tick data, which serve as the baseline friction for all MRM simulations.

| Pair | Mean Spread (BPS) | 
|---|---|
| EURUSD | 0.24 |
| USDJPY | 0.48 |
| EURJPY | 0.51 |
| GBPUSD | 0.73 |
| EURCHF | 0.93 |
| USDCHF | 0.99 |
| USDCAD | 1.18 |
| AUDUSD | 1.40 |
| EURGBP | 1.49 |
| NZDUSD | 1.73 |
| GBPCAD | 2.05 |
| AUDNZD | 2.41 |
| NZDCAD | 2.97 |
| AUDCAD | 3.29 |

## 1. Raw Model Performance
**Goal**: Measure pure predictive power independent of execution friction. These metrics are calculated using the **Out-of-Sample (OOS) Validation Set** and pre-computed **Triple Barrier Labels**.

- **Predictive Precision (AUC)**: Measures how well the model discriminates between "TP" (1) and "SL" (0) outcomes. Uses the full OOS feature set (`X_val`) against realized labels. An AUC of 0.50 is random; 0.60+ is considered strong in high-frequency FX.
- **Signal Probability Calibration**: Compares the model's reported confidence (Softmax probabilities) against realized win rates in the OOS set. Perfect calibration means a signal with 70% predicted probability wins exactly 70% of the time.
- **Signal Density (Recall)**: Measures the volume of trading opportunities available at each confidence threshold. This uses the OOS signal stream but applies a **temporal cooldown filter** (typically 8 bars) to simulate realistic signal frequency and prevent over-counting.

## 2. Definitive Trading Performance (Tick Simulation)
**Goal**: Simulate reality using 1-millisecond resolution tick data.

- **Performance Summary**: The core "pillage" table.
    - **Fill Rate**: The percentage of signals successfully executed as limit orders.
    - **Net PnL**: Total basis points earned after 0.5 BPS transaction cost per trade.
- **Monthly Breakdown**: Checks for "Regime Drift." A robust model should be profitable across various market cycles (Trending, Ranging, High/Low Vol).
- **Equity & Drawdown**: 
    - **Max Drawdown (MDD)**: The largest peak-to-trough decline.
    - **Max Daily Drawdown**: Measures "Sequence Risk" and compliance with firm-wide risk limits (e.g., FTMO's $500 limit).
- **Risk Metrics (Sharpe/Sortino)**: 
    - **Sharpe Ratio**: Risk-adjusted return using daily volatility.
    - **Sortino Ratio**: Same as Sharpe, but only penalizes *downside* volatility (ideal for strategies with large right-tail wins).

## 3. Asset & Behavioral Analytics
**Goal**: Identify pair-level edge and execution patterns.

- **Pair-Level Performance**: Identifies "Toxic Pairs" or pairs with insufficient liquidity for the micro-scalp target.
- **Trade Execution Behavior**:
    - **Avg Duration**: Contrasts the time taken for wins vs. losses. Micro-scalps should hit TP quickly.
    - **Micro-Expectancy**: The average "R" (Reward-to-Risk) per trade.
- **Execution & Fill Analysis**: **(New)** Analyzes the relationship between signal confidence and limit-order fill probability per pair.

## 4. Technical Context & Drift
**Goal**: Operational verification and model health.

- **Key Drivers**: Feature Importance (LightGBM Gain). Shows which signals (e.g., `hour_of_day`) are actually driving the PnL.
- **API Parity Verification**: Compares the Python "offline" prediction against a simulated FastAPI "online" request. This ensures that the serving code isn't introducing bugs or numerical drift.
- **Model Metadata**: Records the exact hyperparameters (LogLoss, Leaves, Depth) and training configuration for full reproducibility.

---
**Data Source**: High-Resolution Tick Data (Parquet) & Servicing Logic (`src/api`).
**Audit Engine**: `src/forge/mrm.py`.
