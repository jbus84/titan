
# Titan MRM Report Specification (Structural Standard)

This document defines the structure, data sources, and analytical methodology of the Titan Model Risk Management (MRM) report. The MRM audit is the final 3-Class (Win/Loss/Timeout) gateway before any specialist model is promoted to the production fleet.

---

### 1.1 Millisecond-Resolution Tick-Path Assessment
The final assessment **MUST** use the "Full Path" of price movement. 
*   **Data Source**: Raw OANDA Tick Data (1ms resolution) from `TICK_ROOT`.
*   **Logic**: Every second of the trade duration is scanned to determine precisely whether the TP, SL, or Vertical Barrier was hit first. 
*   **Prohibition**: 15-minute OHLC approximations (High/Low checks) are strictly prohibited for final production audits as they can hide "Intra-Bar Stop Outs."

### 1.2 Strict Bid/Ask Enforcement
Audit logic assumes **Strict Market Execution** across the full tick path.
*   **Buy Signal**: Entry at **Ask_Price** of the first available tick. TP/SL monitored against the **Bid_Price** stream.
*   **Sell Signal**: Entry at **Bid_Price** of the first available tick. TP/SL monitored against the **Ask_Price** stream.

### 1.3 Convergence Gating (The "Consensus" Rule)
To eliminate directional dissonance and spread-bleeding 'churn', a signal is only valid if the Specialist Fleet achieves **Consensus**:
*   **Production Buy**: Triggered iff (Buy Specialist predicts **Win**) AND (Sell Specialist predicts **Loss**).
*   **Production Sell**: Triggered iff (Sell Specialist predicts **Win**) AND (Buy Specialist predicts **Loss**).
*   **Threshold**: $\text{Prob} > 0.50$ (or optimized specialist threshold).

### 1.4 Spread Neutralization & Economic Space
A specialist model must provide sufficient "Economic Space" to survive millisecond tick-path friction.
*   **Friction Unit**: Total transaction cost ($C$) = Median Spread + Round-trip Commission (0.5 BPS).
*   **Neutralization Rule**: The structural target ($T$) must satisfy $T > 5 \times C$.
*   **Prohibition**: Any model where the average target expansion is $< 8.0$ BPS is prohibited, as the "High-Fidelity Tax" (Intra-bar noise) consumes the statistical edge.

### 1.5 Intra-Bar Integrity Audit
MRM reports must compare the **15m Label Outcome** vs. the **1ms Tick-Path Outcome**.
*   **Success Metric**: > 95% agreement.
*   **Failure Signal**: If more than 5% of "Theoretical Wins" (OHLC) resolve as "Realized Losses" (Ticks), the target is too tight and the model is rejected.

### 1.3 High-Fidelity Timeout PnL
A trade that neither hits TP nor SL within N bars must be exited at the **Vertical Barrier**.
*   **Audit Requirement**: The simulation must record the **Actual Price Drift** (in BPS) and deduct the **Full Exit Spread**.
*   **Exit Price**: 
    - Buy Timeout: Exit at `Bid_Close[t+N]`.
    - Sell Timeout: Exit at `Ask_Close[t+N]`.

---

## 2. Causal Integrity Checks
**Goal**: Detect future-leakage and look-ahead bias.

### 2.1 Regime Gating Verification
The MRM audit must verify that all regime-routing signals are derived from the **Causal Volatility Term Structure**.
*   **Signal**: `Ratio_t = RV_15m / Vol_4h`.
*   **Leakage Check**: The cross-correlation between `Ratio_t` and `Returns[t+k \dots t+N]` must be statistically insignificant (Audit Threshold: < 0.20 absolute correlation).

### 2.2 Feature Lag Audit
Any feature derived from price (e.g., `dist_sma50`) must be calculated using prices available at the bar close **preceding** the entry timestamp. The MRM engine strictly verifies that `Price[Entry+1]` never influences `Signal[Entry]`.

---

## 3. Core Risk Metrics

### 3.1 Raw Performance (Model Intelligence)
*   **Predictive Precision (AUC)**: Measures how well the model discriminates between Win (Class 1) and Loss (Class 0). Target: > 0.60.
*   **Selected Win Rate**: Realized win rate (TPs / (TPs + SLs)) after applying model confidence thresholds. Target: > 70% in High-Velocity regimes.

### 3.2 Trading PnL (Economic Reality)
*   **Net Alpha (BPS)**: Cumulative profit after spreads and timeout costs.
*   **Profit per Trade (PPT)**: Net BPS / Total Trades. Target: > 3.0 BPS.
*   **Maximum Drawdown (MDD)**: Largest peak-to-trough decline (BPS).
*   **Max Daily Drawdown**: Highest realized loss in a single trading day (BPS). **Critical for Prop-Firm / FTMO Compliance.**
*   **Recovery Factor**: Total Alpha / Max Drawdown.

### 3.3 API Parity Assessment
*   **Feature Sync**: Verify every feature in the model (e.g., `dist_sma50`) is available in the Live API payload.
*   **Decision Parity**: Zero discrepancy between the offline audit's signal and the API's simulated output.

---

## 4. Selection Intelligence Monitor
**Goal**: verify the model's "sense of exhaustion."

*   **Elasticity Cluster Analysis**: The MRM report must visualize the model's accuracy against the `dist_sma50` (Elasticity) feature. 
*   **Success Metric**: The model should show a high filter rate (predicting Timeout) when `dist_sma50` is statistically overextended. This proves the **Confirmation Filter** is operating correctly.

---

## 6. Validation Roadmap: The Structural Specialist Audit
To qualify for production, a model must pass the following **Check-Gate Sequence**:

1.  **Physics Audit**: 
    - Verify `Target_t` scales linearly with `Realized Volatility` (Targeting Physics).
2.  **Causal Sovereignty Audit**: 
    - Prove zero inclusion of `avg_dur` or future-biased features in the training set.
3.  **Hifi-Tick-Path Audit**:
    - Pass the `scripts/audit_high_fidelity_ticks.py` test.
    - This audit reconstructs the trade path using millisecond ticks to prove execution sanity.
    - **Threshold**: Net BPS > 0; Zero "Intra-Bar Discrepancies" with 15m labels.
4.  **Confirmations Audit**:
    - Verify that `hour_of_day` and `dist_sma50` are acting as the primary performance filters (Intelligence Check).
5.  **Specialist Calibration**:
    - Finalize probability thresholds (e.g., 0.52 for GBPUSD) based on the highest Sharpe outcome in the OOS set.

## 7. Metadata & Versioning
*   **Audit Engine**: `scripts/walk_forward_optimization.py` (The Production Standard).
*   **Version String**: `tit-struct-v62-hifi`.
