# Index-Relative Strength (IRS) Strategy Specification

## 1. Executive Summary
The Index-Relative Strength (IRS) strategy is a multi-currency **Structural Arbitrage** model. It exploits mean-reverting divergences between individual currency pairs and their synthetic geometric index anchors. Unlike traditional pairs trading, which relies on unstable pair-to-pair correlations, IRS utilizes a global basket of 8 major currencies (G8) to establish a "Fair Value" baseline for every cross-rate in the network.

## 2. Core Thesis: Network Equilibrium & The Ghost Price
The FX market is not a collection of isolated pairs, but a **Global Liquidity Network**. In this network:
1.  **Direct Observation**: The price you see on your terminal for EURGBP.
2.  **The "Ghost" Price (Index Anchor)**: The price implied by the aggregate of all other paths (EURUSD, GBPUSD, EURJPY, GBPJPY, etc.).

### Theory of Stationary Gaps
If the market were perfectly efficient at every millisecond, the *Market Price* and the *Ghost Price* would be perfectly synchronized. However, due to execution lags, liquidity pockets, and idiosyncratic news, the "rubber band" between them stretches. Because the underlying indices represent the **Broad Sentiment** of the world towards a currency, the Market Price eventually collapses back towards this "equilibrium anchor."

### Visual Proof 1: The Stationary Oscillator
Observation: The Index Gap does not trend. It oscillates around a structural mean, providing a bounded trade space that Random Walk price action lacks.
![Oscillator Validation](assets/irs/oscillator_validation.png)

### Visual Proof 2: The "Elastic Snap" Path
By aggregating thousands of $Z > 2.0$ events, we observe the **Structural Snap-Back**. After a divergence reaches its theoretical limit, the average path is a steep return to fair value.
![Snap-Back Event](assets/irs/snapback_event.png)

## 3. Step-by-Step Implementation

### Step 1: Synthetic Index Construction (The "Global Truth")
The core innovation of Titan is the **G11 Global Asset Network**. Instead of valuing a currency against just one other currency (which is noisy), we value it against the *entire world*.

#### A. The Topology
We use an 11-node graph where every node is connected to every other node.
- **Fiat Nodes (8)**: USD, EUR, GBP, JPY, AUD, CAD, CHF, NZD
- **Commodity Nodes (3)**: Gold (XAU), Silver (XAG), Brent (XBR)

```text
                           [EUR] === [GBP]
                             |         |
  [JPY] === [USD Center] === [AUD] === [XAU Gold] === [XAG Silver]
    |                        |
  [CHF] -- [NZD]           [CAD] === [XBR Brent]
```

#### B. The Algorithm (Geometric Mean)
To find the "True Value" of a node (e.g., EUR), we calculate its exchange rate against *all 10 other nodes* and take the **Geometric Mean**. This dampens the impact of any single outlier (e.g., if JPY crashes, it only affects 1/11th of the EUR index).

**Pseudo-Code Logic:**
```python
def compute_global_truth(market_prices):
    # 1. Normalize Connectivity (The "Rosetta Vector")
    # Express value of every asset in a common unit (USD)
    units = {}
    units['USD'] = 1.0
    units['EUR'] = market_prices['EURUSD']
    units['JPY'] = 1.0 / market_prices['USDJPY']
    units['XBR'] = market_prices['XBRUSD'] # Energy Anchor
    # ... for all 11 assets

    # 2. The "Round Robin" Valuation
    indices = {}
    for Asset_A in G11_Assets:
        cross_rates = []
        for Asset_B in G11_Assets:
            if Asset_A == Asset_B: continue
            
            # What is Asset A worth in terms of Asset B?
            # Implied Rate = Unit(A) / Unit(B)
            rate_a_b = units[Asset_A] / units[Asset_B]
            cross_rates.append(rate_a_b)
        
        # 3. Geometric Collapse (The "Truth")
        # Global Index = Geometric Mean of all 10 Cross Rates
        indices[Asset_A] = geometric_mean(cross_rates)
        
    return indices
```

#### C. Why This Works
By including **Brent (XBR)** in the basket:
1.  Titan calculates `CAD/XBR`.
2.  If Oil (`XBR`) collapses, `CAD/XBR` *should* rise (denominator drops).
3.  If `CAD` falls in sympathy, `CAD/XBR` stays flat.
4.  The `CAD_Index` correctly reflects that CAD is weak *because* Oil is weak.
5.  If `USDCAD` hasn't moved yet, the gap opens. **Signal Generated**.

### Step 2: Index Gap Modeling (Feature Engineering)
For any target pair (e.g., EURGBP), we calculate the **Theoretical Price** based on the index anchors.

$$Theoretical\_Pair = \frac{Base\_Index}{Quote\_Index}$$

**Concrete Example:**
Let's calculate the "Fair Value" of **EURGBP** at a specific moment.
1.  **Global Consensus on EUR**: The geometric mean of EUR against the world (USD, JPY, Gold, Oil, etc.) gives an index value of **105.0**.
2.  **Global Consensus on GBP**: The geometric mean of GBP against the world gives an index value of **123.5** (GBP is stronger globally).
3.  **Theoretical Exchange Rate**:
    $$Theoretical = \frac{105.0}{123.5} = 0.8502$$
4.  **The Signal**: If the **Market Price** is currently **0.8550** (EUR is trading higher than it should), we have a gap.
    $$Gap = \ln(0.8550) - \ln(0.8502) \approx +0.0056 \text{ (56 BPS Overvalued)}$$
    - **Action**: The strategy looks at the Z-Score of this Gap. If $Z > 2.0$, we **Short EURGBP** expecting it to snap back to 0.8502.

The **Index Gap** (Primary Feature) is the log-divergence between the market price and the theoretical price.

$$Gap = \ln(Market\_Price) - \ln(Theoretical\_Price)$$

### Step 3: Normalization & Stationarity (Z-Score)
To generate actionable signals, we convert the raw gap into a **Rolling Z-Score**.

1. **Window**: 20-Day rolling lookback (captures structural shifts while filtering noise).
2. **De-meaning**: The gap is de-meaned to remove long-term structural offsets.
3. **Calculation**: $Z = \frac{Gap - \mu_{rolling}}{\sigma_{rolling}}$
4. **Assumption**: $Z$ follows a mean-reverting Gaussian-like distribution with hard physical limits at $|Z| > 3$.

### Step 4: Signal Generation (The "Rubber Band" Entry)
- **Long Entry**: Triggered when $Z < -2.0$ (Pair is undervalued relative to its indices).
- **Short Entry**: Triggered when $Z > 2.0$ (Pair is overvalued relative to its indices).
- **Threshold**: Chosen to ensure the divergence is large enough (> 25 BPS) to clear the **Microstructure Floor**.

### Step 5: Dynamic Exit (Reversion)
The strategy does not use fixed targets. It exits when the structural mispricing is resolved.
- **Exit Logic**: Close position when $Z$ crosses back to **0.0** (Fair Value).
- **Timeframe Scaling**: Validated at 4H (Macro), 1H (Intermediate), and 15m (Aggressive) horizons.

## 4. Quantitative Metrics (Mean Reversion Kinetics)
To answer "How real is this?", we quantified the physical properties of the signals (2025 Audit):

### A. Resolution Time (The "Half-Life")
How long does a $Z > 2.0$ gap take to snap back to zero?
- **Median Duration**: **229 Hours** (~9.5 Days).
- **Implication**: This is a **Swing Trading** strategy. It requires patience to hold through the noise while the global network forces the pair back to equilibrium.

### B. Theoretical Accuracy (The "Elastic Limit")
How closely does the "Global Truth" track the market?
- **Tracking Error (RMSE)**: **155 BPS** (1.55%).
- **Interpretation**: The market can wander ~1.5% away from the G11 Consensus before the "Rubber Band" becomes too tight to sustain. This confirms why our entries ($Z > 2.0$) are effective—they typically trigger well past this 1.5% deviation threshold.

### B. Theoretical Accuracy (The "Elastic Limit")
How closely does the "Global Truth" track the market?
- **Tracking Error (RMSE)**: **155 BPS** (1.55%).
- **Interpretation**: The market can wander ~1.5% away from the G11 Consensus before the "Rubber Band" becomes too tight to sustain. This confirms why our entries ($Z > 2.0$) are effective—they typically trigger well past this 1.5% deviation threshold.

## 5. Machine Learning Integration (The "Brain")
While the IRS Z-Score provides the structural bias, Titan uses **XGBoost Classifiers** to time the entry and filter false positives.

### A. Labeling Strategy (The "adaptive Target")
We use **Volatility-Adjusted Barriers** to define success, ensuring targets are physically reachable in the current regime:
1.  **Barrier Sizing**: Calculated dynamically using the last 24 bars (6 hours).
    - $$Target_N = \sigma_{24} \times \sqrt{N}$$
    - Clamped to $[5 \text{ BPS}, 50 \text{ BPS}]$.
2.  **Upper Barrier (Profit)**: Entry + Target.
3.  **Lower Barrier (Loss)**: Entry - Target.
4.  **Vertical Barrier (Time)**: $N$ Bars (default 12).

- **Label 1 (Buy)**: Price hits Upper Barrier first.
- **Label -1 (Sell)**: Price hits Lower Barrier first.
- **Label 0 (Neutral)**: Price hits Vertical Barrier (timeout) or stays within range.

### B. Feature Engineering
The **IRS Z-Score** ($Z$) is the primary feature, but it is augmented with:
- **Velocity**: Rate of change of the Z-score ($Z_t - Z_{t-1}$).
- **Volatility**: ATR-14 normalized by price.
- **Structure**: Distance from 200-period Moving Average.

### C. Model Architecture
We use a **Regime-Specific Ensemble** trained on 2018-2023 data:
- **Model**: XGBoost Classifier (`max_depth=6`, `n_estimators=1000`).
- **Objective**: `multi:softprob` (Output probability of Buy/Sell/Hold).
- **Inference logic**:
  > IF ($Z < -2.0$) AND ($P(Buy) > 0.53$) THEN **LONG**.
  > IF ($Z > 2.0$) AND ($P(Sell) > 0.53$) THEN **SHORT**.

## 6. Confidence & Robustness (The "Consensus" Proof)
To ensure the Theoretical Price is not a circular artifact of the pair's own history, we conducted a **Leave-One-Out (LOO) Robustness Audit**.

### The "Global Consensus" Discovery
We compared two ways of deriving the Fair Value of EURGBP:
1.  **Triangle Leg (Local)**: Deriving EURGBP purely from EURUSD/GBPUSD.
2.  **G8 Network (Global)**: Deriving EURGBP from the aggregate of 6 other nodes (JPY, AUD, CAD, CHF, NZD).

**Audit Findings:**
- **Triangle Efficiency**: The local USD-leg manages the price within **0.38 BPS**.
- **Global Network Divergence**: The G8 aggregate allows for divergences of **29.1 BPS**.

### Why This is Robust
The strategy does not rely on any single pair's "correctness." Instead, it uses the **Collective Intelligence** of the global network. Even if execution lags occur in the USD-leg, the other 6 nodes act as an "Ensemble" that enforces the 29 BPS structural boundary.

**Conclusion**: The signal is an emergent property of the global liquidity net. It cannot be "faked" by a single malfunctioning pair, making it one of the most robust alpha sources in the Titan portfolio.

## 5. Distribution of "Structural Meat"
... (previous distribution section) ...

## 5. Key Assumptions & Constraints
- **Microstructure Floor**: Assumes round-trip execution costs are $\le 2.5$ BPS. If friction exceeds divergence magnitude, alpha is destroyed.
- **Network Integrity**: Assumes all 11 nodes (G8 + 3 Commodities) are available. Missing Oil/Gold data degrades the index quality, reverting it to a Fiat-only proxy.
- **Correlation Stability**: Assumes the G11 basket provides enough diversification that idiosyncratic news in one pair doesn't break the entire index anchor.
- **Stationarity**: Relies on the ADF-proven stationarity of the Index Gap (P < 0.01).

## 6. Performance Profile (2022-2025 Audit)
| Frequency | Total Alpha | Avg BPS/Trade | Win Rate |
|-----------|-------------|---------------|----------|
| 4-Hour    | +6,743 BPS  | 39.2 BPS      | 56.4%    |
| 1-Hour    | +18,034 BPS | 27.1 BPS      | 55.7%    |
| 15-Minute | +35,227 BPS | 12.9 BPS      | 47.7%    |

> [!IMPORTANT]
> **Performance Attribution**: The results above are from the **Rule-Based Prototype** (Pure $Z > 2.0$ Reversal) without ML filtration.
> - **Role of Z-Score**: It is a **State Filter**, not a tactical predictor. It tells us *where* the market is (Overextended), not *when* it will turn.
> - **Role of ML**: The XGBoost model adds *Timing* (Session/Volatility awareness), improving the Win Rate from 47% (Raw) to 71% (ML-Enhanced) by avoiding "Cheap but Falling" traps.

### C. Performance Mechanics & Rules (Phase 6 Audit)
Detailed breakdown of the **Rule-Based Prototype** behavior across timeframes. This data confirms the strategy works by cutting losses early (Avg Loss -10 BPS) and letting structural reversion run (Avg Win +40 BPS).

#### 1. The Rules of Engagement
| Parameter | Value | Logic |
| :--- | :--- | :--- |
| **Logic** | Mean Reversion | Fade divergences between Price and G11 Index |
| **Entry Trigger** | $ZScore > 2.0$ | Statistical extremum (approx. 95th percentile) |
| **Exit Trigger** | $ZScore < 0.0$ | Return to consensus fair value |
| **Take Profit** | None (Dynamic) | We ride the full reversion wave until $Z=0$. |
| **Stop Loss** | None (Prototype) | Relies on structural rubber-band physics |
| **Z-Window** | 120 Bars | 15m (30h Cycle) vs 4H (20d Cycle) |

#### 2. Performance Mechanics (Per Trade)
The "Secret Sauce" is the asymmetric Reward-to-Risk profile.

| Metric | 15-Minute (Micro) | 1-Hour (Swing) | 4-Hour (Macro) |
| :--- | :--- | :--- | :--- |
| **Trade Freq** | ~212 / Pair / Year | ~47 / Pair / Year | ~11 / Pair / Year |
| **Win Rate** | **45.6%** | **59.4%** | **62.9%** |
| **Avg Win** | **+40.9 BPS** | **+64.1 BPS** | **+63.9 BPS** |
| **Avg Loss** | **-10.4 BPS** | **-25.7 BPS** | **-57.1 BPS** |
| **Reward:Risk** | **3.9 : 1** | **2.5 : 1** | **1.1 : 1** |
| **Max DD** | **-209 BPS** | -372 BPS | -147 BPS |

> **Key Insight**: The 15m timeframe has a lower Win Rate (45%) but a massive **3.9R payout**. It acts like a "option buyer" strategy—small frequent costs (10 BPS) for large structural payouts (40 BPS).

#### 3. Position Management & Exit Logic
- **Single Position Logic**: We hold **Maximum 1 Position** per pair. No stacking, martingale, or averaging down.
- **Exit Trigger**: The position is closed **strictly when $Z$ crosses 0.0**.
    - This means we hold until the gap fully closes (reverts to mean).
    - If the Z-Score hovers at 1.0 for days, we hold for days.
- **Why No Stop Loss? (Prototype)**: The backtest relies on the assumption that *Currency Valuations must eventually converge*. In Production (ML), we enforce a Volatility-Adjusted Stop Loss to prevent "regime change" blowups.

### Interpretation of Timeframe Dynamics
Why does the 15-Minute timeframe generate **5x more Alpha** (+35k vs +6k) despite the 10-day structural Half-Life?

1.  **4-Hour (Pure Signal)**: Smoothes out intraday noise. It only trades major structural dislocations.
    - **Pro**: High Win Rate (56%), High Profit Per Trade (39 BPS).
    - **Con**: Misses intraday opportunities where price spikes momentarily ($Z > 2.0$) and reverts before the 4H bar closes.
2.  **15-Minute (Signal + Volatility)**: Captures the structural trend **PLUS** the noise around it.
    - **Mechanism**: It enters on intraday "Wicks" (better entry price) and exits on intraday noise (faster turnover).
    - **Trade-off**: Much higher volume of trades leads to massive Total Alpha, but the "Noise Tax" lowers the Win Rate (47%) and Avg Trade (12.9 BPS).
    - **Role**: 15m is the **Aggressive Earner**, while 4H is the **Safe Anchor**.

> [!NOTE]
> **Resolving the Paradox**: Even though the *Structural Gap* takes ~10 days to resolve (Metric 4A), we use the **15-Minute** chart for execution because price does not move in a straight line. The 15m algorithm treats the 10-day gap as a "Bias," scalping the hundreds of micro-corrections that happen along the path to equilibrium. We are using a microscope (15m) to execute a marathon (10-day) view.

## 7. Multi-Asset Anchors (Phase 93: Gold, Silver, & Brent)
To further immunize the strategy against "Fiat Debasement", we expanded the index basket to include **Gold (XAU)**, **Silver (XAG)**, and **Brent Oil (XBR)**.

- **Objective**: Create a "Hard Asset + Energy" anchor to triangulate fiat value against Real Goods.
- **Audit Results (2025-2026)**:
    - **Relative Improvement**: **+272.6%** Alpha Generation.
    - **Impact**: The addition of the Energy Node (Brent) drastically improved the system's ability to filter out "Cost-Push" inflation moves from "True" currency moves.
    - **Visual Proof**: The Multi-Asset equity curve explodes upward relative to the Fiat-only baseline.
    
![Multi-Asset Impact](assets/irs/irs_energy_comparison.png)

## 8. Component Map
- **Generator**: [`src/strategy/irs_generator.py`](./../src/strategy/irs_generator.py)
- **Construction**: [`scripts/build_currency_indices.py`](./../scripts/build_currency_indices.py)
- **OHLC Builder**: [`scripts/build_realistic_ohlc.py`](./../scripts/build_realistic_ohlc.py)
- **Forensic Audit**: [`scripts/debug_irs_spike.py`](./../scripts/debug_irs_spike.py)
- **Configuration**: [`src/core/ftmo_config.py`](./../src/core/ftmo_config.py)
