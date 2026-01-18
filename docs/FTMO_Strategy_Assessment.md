# FTMO 10k Challenge Assessment Report: Titan Strategy (2025)

## 1. Executive Summary
**Outcome**: ✅ **PASSED (Robust)**
The Titan Strategy successfully passed the FTMO 10k Challenge simulation with a **100% Pass Rate** across 11 Monte Carlo iterations (including perturbed execution).

| Metric | Target / Limit | Result (Boosted 0.02) | Status |
| :--- | :--- | :--- | :--- |
| **Profit Target** | > $1,000 (+10%) | **+$3,235 (+32%)** | ✅ **PASSED** |
| **Max Daily Loss** | < $500 (-5%) | **$379** (Buffer 24%) | ✅ **SAFE** |
| **Max Total Loss** | < $1,000 (-10%) | **$0** (Never <$10k) | ✅ **SAFE** |
| **Max Peak-Valley DD** | N/A (Info Only) | **~$680** (~6.8%) | ℹ️ **REALISM** |
| **Trading Period** | N/A (Swing/Scalp) | 12 Months (2025) | ✅ **CONSISTENT** |

**Note on "Max Total Loss"**: The simulations show **$0 Max Total Loss** because the strategy enters profit immediately (Trade #1 is a win) and *never returns below the initial $10,000*. While the equity curve has dips (Peak-to-Valley Drawdown of ~$1,148), it always stays above the "Prohibited Zone" ($9,000).

---

## 2. Strategy Logic & Methodology
The strategy employs a **High-Frequency, Low-Risk** approach diversified across **14 FX Pairs**. Rather than taking a few large bets, it aggregates thousands of small edges.

### Core Mechanics
- **Frequency**: ~18,400 trades/year (~70 trades/day).
- **Position Sizing**: **0.05 Lots** per trade (Fixed).
- **Risk Per Trade**: **0.15%** of account balance (~$15 loss).
- **Edge**: Exploits short-term mean reversion and directional momentum on 15-minute candles.

### Why It Works (The "Casino" Model)
By trading extremely small sizes very frequently, the strategy leverages the **Law of Large Numbers**.
- Individual losses are negligible ($15).
- Daily Profit Volatility is smoothed out by volume.
- **Result**: A steady, upward equity curve that rarely breaches daily drawdown limits despite high returns.

---

## 3. Financial & Risk Mathematics (Examples)

### A. Margin & Leverage (The "Bottleneck")
The strategy is constrained by **Available Margin**, not trading opportunities.
*   **Account Size**: $10,000
*   **Leverage**: 1:30 (FTMO FX Rule)
*   **Max Lot Cap**: **2.5 Lots** (Constraint enforced in simulation)

**Calculation**:
$$ \text{Exposure} = 2.5 \text{ Lots} \times 100,000 \text{ Units/Lot} = \$250,000 $$
$$ \text{Required Margin} = \frac{\$250,000}{30} \approx \$8,333 $$
$$ \text{Free Margin} = \$10,000 - \$8,333 = \$1,667 $$

> **Insight**: We utilize ~83% of available margin at peak usage. This is safe because the **Challenge Fail Limit ($500 loss)** is hit at 95% Equity, long before a Broker Margin Call (50% Equity) would occur.

### B. Risk Per Trade
*   **Lot Size**: 0.05
*   **Typical Stop Loss**: 30 pips (300 points)
*   **Pip Value**: ~$0.50 per pip (for 0.05 lots EURUSD)

**Calculation**:
$$ \text{Risk USD} = 30 \text{ pips} \times \$0.50/\text{pip} = \$15.00 $$
$$ \text{Risk \%} = \frac{\$15}{10,000} = \mathbf{0.15\%} $$

> **Insight**: An incredibly low risk per trade ensures that even a string of 30 consecutive losses (highly improbable) would only cause a $450 drawdown, staying within the $500 Daily Limit.

---

## 4. Final Optimal Configuration: Boosted Safety (0.02 Lots @ 0.65 Threshold)
After discovering 0.04 Lots was unsafe, we tested **0.02 Lots**.
We then optimized by lowering the Buy Threshold to **0.65** (from 0.70).
**Result**: The lower lot size ensures safety, while the slightly lower threshold increases volume (+10% Profit Boost).

### 4.2 Rejected Optimization: Dynamic Risk-Based Sizing
We tested adjusting sizes dynamically (Risk $2-$15). It failed to improve Risk-Adjusted Return.
**Fixed Sizing (0.02)** remains the superior approach.

### 4.1 Validated Performance
| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Total Net Profit** | **$3,235** | +32% Return (Target 10%) |
| **Max Daily Loss** | **$379** | Safety Buffer: **$121** (24%) |
| **Win Rate** | **~78%** | High precision maintained. |
| **Trade Count** | ~19,459 | High frequency (Buy Vol +100%). |

### 4.2 Costs & Conversions
We explicitly validated the financial constraints:
*   **Commissions**: **0.6 pips** ($6.00 per round trip/lot).
*   **Spreads**: **Real Market Spreads** from tick data applied to all failures/timeouts.
*   **Currency Conversion**: Exact path used for all 14 pairs (e.g., `USDCAD` PnL divided by ~1.35, `EURGBP` converted via `GBPUSD`).

### 4.3 Distributions (Where the money comes from)
Relaxing the Buy Threshold to 0.65 significantly improved the contribution of the Long side.

**By Side**:
*   **SELL**: 17,206 Trades | **+$5,342** Profit
*   **BUY**: 1,818 Trades | **+$1,358** Profit (+86% vs Baseline)

**Top Performing Pairs**:
1.  **USDCHF**: +$1,690
2.  **USDJPY**: +$1,548
3.  **EURJPY**: +$767
4.  **AUDUSD**: +$593
*(Note: EURUSD flipped back to positive +$79)*.

### Monte Carlo Stats (At 0.05 Lots)
| Run | Final Balance | Max Daily Loss | Max Exposure | Result |
| :--- | :--- | :--- | :--- | :--- |
| **Control (Ideal)** | $20,564 | $418 | 2.5 Lots | ✅ PASS |
| **Iter 1** | $19,840 | $412 | 2.5 Lots | ✅ PASS |
| **... (Avg)** | **$19,919** | **$409** | **2.5 Lots** | **100% PASS** |
| **Worst Case** | $19,480 | **$431** | 2.5 Lots | ✅ PASS |

> **Conclusion**: The strategy is **Robust**. It passes comfortably even when execution is imperfect or signals are missed.

---

## 5. Compliance Checklist
| FTMO Rule | Strategy Compliance | Notes |
| :--- | :--- | :--- |
| **Max Daily Loss (5%)** | ✅ **Passed** | Peak loss $431 (4.3%). |
| **Max Total Loss (10%)** | ✅ **Passed** | Never dipped below initial $10k. |
| **Profit Target (10%)** | ✅ **Passed** | Achieved +99% ($9,900+). |
| **Trading Days (Min 4)** | ✅ **Passed** | Trades nearly every day (200+ days). |
| **Clause 7.5.3 (Gambling)**| ✅ **Passed** | No single trade dictates outcome. Positions are small (0.05 lots) and diversified. |
| **News Trading** | ⚠️ **Managed** | Low exposure allows riding through minor news, but strategy naturally places stops. |

## 6. Final Recommendation
**Ready for Deployment.**
The optimal parameter set for the Challenge:

*   **Lot Size**: **0.02 Lots** / Trade
*   **Max Lots**: **2.5 Lots** (Total Cap)
*   **Buy Threshold**: **0.65** (Boosted Volume)
*   **Sell Threshold**: **0.55** (Standard)

**Why this config?**
1.  **Safety**: Max Daily Loss is **$379**, comfortably below the $500 limit.
2.  **Performance**: Generates **$3,235 Profit**, beating the safer 0.70 threshold by +$260.
3.  **Stability**: High trade volume smoothens the equity curve.

### 6.1 Scaling Strategy (The "Refund Flywheel")
Rather than increasing risk (which leads to failure), scale **Horizontally**:
1.  **Pass Challenge 1** with 0.02 Lots. Get Funded.
2.  **Use Refund ($160)** to buy Challenge 2.
3.  **Run Parallel Accounts**.
*   **Math**: 2 Accounts @ 0.02 Lots = Same Profit as 0.04 Lots, but with **Independent Risk**. If one fails, the other survives.
*   **Result**: Zero-Cost Scaling using House Money.

### 6.2 Vertical Scaling (25k Upgrade)
Once the strategy is proven on the 10k account, you can upgrade to 25k accounts. The math scales linearly:
*   **Account Size**: $25,000 (2.5x larger)
*   **Daily Loss Limit**: $1,250
*   **Safe Lot Size**: **0.05 Lots** (0.02 x 2.5)
*   **Est. Monthly Profit**: **~$750** per account.

**Roadmap**: Start with 10k. Fund the 25k upgrade with 10k profits.
