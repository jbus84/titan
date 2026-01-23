# Titan MRM Report Specification

This document defines the structure, data sources, and analytical methodology of the Titan Model Risk Management (MRM) report. The MRM audit is the final gateway for any model before it is promoted to the production serving layer.

---

## 0. Strategy & Data Lineage
**Goal**: Contextualize the audit environment.

- **Data Scope**: Defines the "Time Domain" for training (In-Sample) and validation (Out-of-Sample/OOS). It ensures that the audit is strictly testing data the model has never seen.
- **Execution Protocol**: Definitive rules for the simulation.
    - **Limit Entry**: Assumes the bot places a limit order at the mid-price. 
    - **Passive Exits**: TP and SL are treated as limit orders where price must *touch* the target to trigger.
    - **Time Barrier**: A hard "Exit at Market" rule (2 Hours / 8 Bars) to prevent "zombie" trades.

### 0.2.1 Structural Divergence: Labeling vs. Execution (The "Safety Gap")
A critical feature of the Titan MRM is the deliberate mismatch between how the model is trained and how it is deployed. This creates a "Margin of Safety."

| Feature | Training (Labeling) | Production (Serving) | Purpose of Divergence |
| :--- | :--- | :--- | :--- |
| **Entry Method** | **Aggressive Market** (Ask Close) | **Passive Limit** (Mid Price) | Forces model to find alpha strong enough to "pay the spread" during training. |
| **Target (TP)** | **5.0 BPS** | **5.0 BPS** | Surgical micro-scalp target. |
| **Stop Loss (SL)** | **5.0 BPS** (Symmetric) | **100.0 BPS** (Defensive) | The 20x "Volatility Buffer" ensures that live trades have significantly more room to resolve than the training labels. |
| **Time Horizon** | **120 Minutes** (8 Bars) | **120 Minutes** | Syncs path-dependency between training and execution. |
| **Threshold** | **0.50** (Class Parity) | **0.50** (Audit) / **0.72** (Prod) | MRM audits the "raw edge" at 0.50 to guarantee profitability before adding the 0.72 safety filter. |
| **Cost Modeling** | **Built-in Spread** | **Fixed Fee (0.5 BPS)** | Training overcomes raw spread; serving deducts 0.5 BPS round-trip commission. |

**The "Safety Gap" Logic**:
By training on "Aggressive" market-entry labels (paying the spread) but executing with "Passive" limit orders (mid-price entry), we ensure that any model promoted by the MRM has a structural edge. If a model is profitable under aggressive "Labeling" conditions, its performance in a passive "Limit" environment (monitored by the MRM tick simulation) is significantly more robust.

### 0.3 Data Integrity: Bid/Ask & OHLC
Titan utilizes dual-stream OHLC data (Bid-OHLC and Ask-OHLC) to ensure that spread friction is accounted for at every step of the development cycle.

- **Aggressive Training Labels**: 
    - **BUY** signals are trained assuming entry at the **Ask Close** and exiting at the **Bid High/Low**.
    - **SELL** signals are trained assuming entry at the **Bid Close** and exiting at the **Ask Low/High**.
    - This creates an inherent "Negative Edge" that the model must overcome to find true alpha.
- **Realistic Tick Simulation**:
    - The simulation engine uses raw tick-by-tick Bid and Ask streams.
    - **Limit Orders** are fills only when the price crosses the spread (e.g., a Buy Limit fills only when the **Bid** touches the limit price), providing a ultra-conservative estimate of fill probability.

### 0.4 Market Context: Comparative Spread Analysis
The following table provides the distribution of spreads observed in the 2025 tick data compared to Typical ECN (Raw) and FTMO Challenge benchmarks. 

Titan utilizes **Median** spreads for simulation to ensure robustness against news-driven outliers. Note that Titan's tick-based medians are intentionally conservative compared to best-case ECN quotes.

| Pair | Titan Median | Titan 95th Pct | Industry ECN (Avg) | FTMO Benchmark |
|---|---|---|---|---|
| EURUSD | 0.25 | 0.33 | 0.10 | 0.20 |
| USDJPY | 0.37 | 0.93 | 0.20 | 0.40 |
| EURJPY | 0.48 | 0.73 | 0.40 | 0.60 |
| GBPUSD | 0.66 | 0.99 | 0.30 | 0.60 |
| EURCHF | 0.84 | 1.30 | 0.80 | 1.00 |
| USDCHF | 0.94 | 1.26 | 0.70 | 0.80 |
| USDCAD | 1.06 | 2.02 | 0.50 | 0.70 |
| EURGBP | 1.24 | 2.37 | 0.60 | 0.80 |
| AUDUSD | 1.37 | 1.79 | 0.40 | 0.60 |
| NZDUSD | 1.72 | 2.24 | 0.50 | 0.70 |
| GBPCAD | 2.01 | 2.55 | 1.50 | 2.00 |
| AUDNZD | 2.08 | 3.18 | 1.50 | 2.00 |
| NZDCAD | 2.69 | 3.63 | 1.50 | 2.20 |
| AUDCAD | 3.14 | 4.64 | 1.50 | 2.00 |

> [!NOTE]
> All values are in Basis Points (BPS). 1 BPS = 0.01% of price.

## 1. Raw Model Performance
**Goal**: Measure pure predictive power independent of execution friction. These metrics are calculated using the **Out-of-Sample (OOS) Validation Set** and pre-computed **Triple Barrier Labels**.

- **Predictive Precision (AUC)**: Measures how well the model discriminates between "TP" (1) and "SL" (0) outcomes. Uses the full OOS feature set (`X_val`) against realized labels. An AUC of 0.50 is random; 0.60+ is considered strong in high-frequency FX.
- **Signal Probability Calibration**: Compares the model's reported confidence (Softmax probabilities) against realized win rates in the OOS set. Perfect calibration means a signal with 70% predicted probability wins exactly 70% of the time.
- **Signal Density (Recall)**: Measures the volume of trading opportunities available at each confidence threshold. This uses the OOS signal stream but applies a **temporal cooldown filter** (typically 8 bars) to simulate realistic signal frequency and prevent over-counting.

## 2. Definitive Trading Performance (Tick Simulation)
**Goal**: Simulate reality using 1-millisecond resolution tick data.

- **Performance Summary**: The core "pillage" table.
    - **Fill Rate**: The percentage of signals successfully executed as limit orders.
    - **Transaction Costs**: 0.5 BPS fixed cost per trade (Round Trip). Based on institutional flat fees of $5/lot on $100,000 contracts.
    - **Net PnL**: Total basis points earned after deducting transaction costs.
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
