# GoldRush: Quantitative FX & Metal Strategies

This repository contains two validated, profitable quantitative trading strategies focused on the microstructure of Gold (XAUUSD) and Major FX pairs.

## 1. DTW Futures Lead-Lag Strategy (The "Speed" Alpha)
A microstructure mean-reversion strategy that exploits the 10-20 minute "price discovery lag" between CME Futures and Spot FX.

*   **Logic**: Futures prices (CME) lead Spot prices for "Tier 1" assets (EUR, JPY, Gold) due to institutional volume. We use Dynamic Time Warping (DTW) to measure this lag in real-time. When the lag exceeds a threshold (e.g., Futures are 15 minutes "ahead"), we trade Spot to catch up.
*   **Assets**: EURUSD, USDJPY, XAUUSD (Gold).
*   **Performance (2025 Validated)**:
    *   **Sharpe Ratio**: ~6.14
    *   **Win Rate**: ~53%
    *   **Net PnL**: +13,334 bps (Annualized)
    *   **Max Drawdown**: -2,151 bps
*   **Key Features**:
    *   **Circuit Breaker**: Stops trading after 5 consecutive losses, creating a "volatility filter" for bad regimes.
    *   **Time Filters**: Avoids major US news (Hour 13 UTC) but aggressively trades market opens/closes.
    *   **Execution**: Passive limit orders to capture spread (~1.5 bps cost tolerance).

## 2. DTW Dislocation Arbitrage (The "Basis" Alpha)
A Statistical Arbitrage strategy that exploits "Regime B" dislocations where the Z-Score relationship between Futures and Spot breaks down.

*   **Logic**: Monitoring the **Basis Spread** (Difference between Z-Scored Futures and Spot prices). When the spread exceeds a critical threshold (e.g., > 0.1 Sigma) implies a "Dislocation" event. We trade Spot *towards* Futures (Mean Reversion), expecting the spread to converge.
*   **Assets**: Gold Futures (GC) / Spot Gold (XAUUSD).
*   **Performance (EDA Simulation)**:
    *   **Win Rate**: ~53%
    *   **Avg PnL**: Positive (after costs).
    *   **Edge**: Captures temporary liquidity fractures ("Regime B") where prices decouple.
*   **Relation to Strat 1**: Strat 1 trades the *Lag* (Time). Strat 2 trades the *Spread* (Price/Value). They are complementary.

## Repository Structure
- `src/`: Source code for data processing, model training, and backtesting.
- `src/analysis/`: Analysis scripts for deep validation (Streak analysis, PnL matrices).
- `docs/dtw_strategy.md`: Detailed specification of the DTW strategy logic.
- `data/`: Processed parquet files (Futures/Spot aligned data).

## Getting Started
1.  **Data**: Requires CME Futures data (Databento) and Spot FX data (Histdata).
2.  **Run DTW Scan**: `python3 src/dtw_signal.py` (Generates lags).
3.  **Backtest**: `python3 src/analysis/backtest_dtw_limit.py`.
