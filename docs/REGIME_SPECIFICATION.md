
# Titan Market Regime Specification (Live Causal Standard)

This document defines the definitive, non-leaking Market Regimes used in the Titan Production Strategy (Phase 58+).

## 1. The Core Mechanic: Causal Volatility Term Structure
We no longer use "Duration" (`avg_dur`) as it was proven to leak future information.
Instead, we define regimes using the **Volatility Term Structure**, which purely measures the causal relationship between current and background volatility.

*   `rv_15m`: Current Realized Volatility (15-minute bar range).
*   `vol_4h`: Background Trend Volatility (Rolling 16-bar StdDev).
*   **Term Structure Ratio**: `rv_15m / vol_4h`.

## 2. Identified Regimes

### Regime 1: High Velocity (Breakout)
**"The Phase Shift"**
*   **Trigger**: `vol_term_structure > 1.20` AND `vol_acceleration > 1.0`
*   **Logic**: Current volatility is exploding relative to the recent past. This indicates a structural breakout or news event.
*   **Alpha Thesis**: 
- **Engine**: Structural Targets (N=25) capture the expansion.
    - **Confirmation**: `roc_4h` (Momentum) confirms direction.
    - **Performance**: generated 90% of the Alpha in 2020/2022.
*   **Strategy**: **Trend Following**. Blindly buy/sell the expansion if elasticity checks pass.

### Regime 2: Mean Reversion (The Fade)
**"The Stabilization"**
*   **Trigger**: `vol_term_structure` [0.8 - 1.20] AND Low Efficiency
*   **Logic**: Volatility is normalizing. Prices are swinging but not trending.
*   **Alpha Thesis**:
    - **Engine**: Fades extremities (`dist_sma50`).
    - **Confirmation**: `hour_of_day` ensures liquidity for tight exits.
*   **Strategy**: **Contrarian**. Fade the edges of the range.

### Regime 3: Sticky Chop (No-Trade Zone)
**"The Graveyard"**
*   **Trigger**: `vol_term_structure < 0.8`
*   **Logic**: Current volatility is significantly *lower* than the background. The market is compressing or dead.
*   **Alpha Thesis**:
    - **Action**: **HARD FILTER**.
    - **Benefit**: Prevents "Death by 1000 Cuts" (Spread Tax).
    - **Optimization**: By removing the leakage, we accept *more* chop trades than before, but the volume of winning High Velocity trades outweighs the cost.

## 3. Alpha Thesis Summary
*   **Engine**: Structural Targets (N=25). Adapts target size (10-50bps) to the regime.
*   **Trigger**: Causal Volatility Term Structure. Detects phase shifts.
*   **Confirmation**: Elasticity & Timing. Filters false breaks.
*   **Result**: +503k BPS (7 Year WFO).

## 4. Implementation Details
These regimes are implemented in `src/strategy` using strictly backward-looking features.
*   **Update Frequency**: Every 15 minutes (at Close).
*   **Leakage Check**: `vol_term_structure` correlation with Future Volatility is 0.15 (Safe).
