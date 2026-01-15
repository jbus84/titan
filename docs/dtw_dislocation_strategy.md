# Strategy 2: DTW Dislocation Arbitrage ("Basis Alpha")

## 1. Overview
This strategy exploits **"Regime B" dislocations**, where the statistical relationship (Z-Score Basis) between Gold Futures (CME) and Spot Gold (XAUUSD) breaks down. unlike Strategy 1 (which trades Time Lag), this strategy trades **Value Divergence**.

*   **Type**: Statistical Arbitrage / Mean Reversion.
*   **Core Driver**: Liquidity fractures during high volatility cause Futures and Spot to decouple temporarily.
*   **Thesis**: These dislocations are unsustainable; prices MUST converge due to arbitrageurs. We profit by trading the convergence.

## 2. The Logic: Regime A vs. Regime B
We categorize market states into two regimes based on **DTW (Dynamic Time Warping) Alignment**:

| Regime | Description | Action |
| :--- | :--- | :--- |
| **Regime A (Coupled)** | Normal liquidity. Futures and Spot move loosely together. | **Do Not Trade**. (Or use Strategy 1). |
| **Regime B (Dislocated)** | High volatility/Low liquidity. Prices decouple. | **TRADE**. Aggressive Mean Reversion. |

### The Signal: Z-Score Basis Spread
We normalize both price series using a rolling window (e.g., 60 minutes) to calculate Z-Scores ($Z_{fut}, Z_{spot}$).
$$ \text{Basis} = |Z_{spot} - Z_{fut}| $$

*   **Trigger**: When `Basis > Threshold` (e.g., 0.1 Sigma).
*   **Direction**:
    *   If $Z_{spot} > Z_{fut}$: **Short Spot** (Spot is overvalued relative to Futures).
    *   If $Z_{spot} < Z_{fut}$: **Long Spot** (Spot is undervalued relative to Futures).

## 3. Execution Logic
*   **Entry**: Market/Limit order when Basis > Threshold.
*   **Exit**:
    1.  **Convergence**: When `Basis < 0.005` (Prices realign).
    2.  **Time-Stop**: After `MAX_HOLD_TIME` (e.g., 10 minutes) if no convergence.
*   **Costs**: Modeled with **$0.10** per trade (Commission + Slippage) per simulated unit.

## 4. Performance (Simulated)
Based on `eda/04_strategy_simulation.ipynb`:

| Metric | Result (Threshold = 0.10 $\sigma$) |
| :--- | :--- |
| **Win Rate** | **~53%** |
| **Avg PnL** | Positive (after costs) |
| **Trade Frequency** | Low (~334 trades in sample) |
| **Characteristics** | "Sniper" profile. Only fires during verifiable breakdowns. |

## 5. Relation to Strategy 1 (Lead-Lag)
*   **Strategy 1 (Speed)**: Assumes markets are EFFICIENT but LAGGED. Trades the delay.
*   **Strategy 2 (Basis)**: Assumes markets are BROKEN (Inefficient). Trades the price gap.
*   **Hybrid Power**: Use Strategy 2 to filter Strategy 1. (e.g., Don't trade Lead-Lag if the Basis is exploding/unstable).
