# Titan Strategy: Execution & Management

## Overview
Titan is a **Machine Learning based Directional Strategy** for FX majors. It does not use blind limit orders; it uses high-precision probability forecasts to execute directional trades with strict risk management.

## Core Strategy Logic

### 1. The Signal
*   **Trigger**: LightGBM Classifier Probability > **0.70**.
*   **Input**: 57 Features including:
    *   **Volatility Lags**: 1h, 4h, 8h, 12h, 24h lookbacks (Comparing current market to past cycles).
    *   **Technical**: RSI, ROC, Distance to SMA.
    *   **Market Structure**: Spread ratios, Time of Day.
*   **Target**: Predictive of >20bps gain within 4 hours.

### 2. Execution Logic (Conservative)
Titan allows for two execution modes. The **Conservative** mode is the production default to ensure robustness against slippage and execution delays.

| Mode | Entry Price | Edge Assumption | Status |
|------|-------------|-----------------|--------|
| **Conservative** | Mid-Price (Market) | **0.0 bps** | **PRODUCTION DEFAULT** ✅ |
| **Aggressive** | Limit on Bid/Ask | +0.5 bps | Experimental (Removed) |

*   **Entry**: Market Order immediately upon candle close (15m bar).
*   **Delay**: Assumed instant fill at the open of the next bar.

### 3. Trade Management (The "Race")
Once entered, the trade is managed by a Tick-By-Tick simulation loop that races three conditions:

#### A. Take Profit (TP)
*   **Target**: **+20 bps** (0.20%)
*   **Logic**: Captures quick momentum bursts or mean reversion snaps.
*   **Hit Rate**: ~62-63% of trades hit this target.

#### B. Stop Loss (SL)
*   **Target**: **-30 bps** (-0.30%)
*   **Logic**: Wide enough to breathe (1.5x TP), prevents premature stop-outs in noisy FX markets.
*   **Risk**: Hard cap on loss per trade.

#### C. Time Exit (Timeout)
*   **Duration**: **4 Hours** (16 bars).
*   **Logic**: Ideally, alpha decays after 4 hours. If neither TP nor SL is hit, the forecast is no longer valid.
*   **Action**: Close immediately at Market Price.
*   **PnL Contribution**: `(Exit Price - Entry Price)`. Usually small positive or negative drift.

### 4. Pair Universe (Titan 2.0)
The strategy runs on a filtered set of liquid pairs to maximize stability:
*   **Included**: GBPUSD, EURUSD, USDJPY, AUDUSD, USDCAD, etc.
*   **Excluded**:
    *   **CHF Pairs** (USDCHF, EURCHF): Intervention risk, poor technical adherence.
    *   **AUDNZD**: Mean reverting "chop" that confuses the directional model.

## Why This Works
1.  **Regime Awareness**: 24h lags allow the model to sense if "Tokyo today is hotter than Tokyo yesterday", adapting to daily volatility cycles.
2.  **Asymmetric Risk**: While TP < SL (20 vs 30), the **Win Rate (>60%)** creates a positive expectancy.
3.  **Capital Preservation**: The Time Exit prevents "zombie trades" from clogging capital, recycling margin for new opportunities.
