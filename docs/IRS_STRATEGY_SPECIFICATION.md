# Index-Relative Strength (IRS) Strategy Specification

## 1. Executive Summary
The Index-Relative Strength (IRS) strategy is a multi-currency **Structural Mean-Reversion** model. It exploits divergences between market prices and synthetic index anchors computed from a **G11** basket (USD, EUR, GBP, JPY, AUD, CAD, CHF, NZD, XAU, XAG, XBR). The production implementation uses a **least-squares (LSQ) log-space solve** to estimate currency units each bar (USD anchored), then derives theoretical cross rates and trades when the rolling Z-score of the log-gap exceeds a threshold **and** a minimum gap floor (default 25 BPS).

## 1.B. The Retail Alpha Thesis (The Goldilocks Zone)
Why does this alpha exist, and why hasn't it been arbitraged away by HFTs or Banks? The answer lies in the **Timeframe Gap**.

### 1. The Institutional Void
-   **High-Frequency Trading (HFT) (Microseconds)**: They care about order book imbalance and millisecond latency. They do not care about a 20-day "Fair Value" drift. It's too slow for them.
-   **Macro Funds (Months)**: They trade interest rate differentials and GDP prints. A 40 Basis Points (BPS) deviation in EURGBP is "noise" to a Soros-style fund positioning for a 20% move.

### 2. The Retail Edge
This strategy lives precisely in the **Intermediate Structural Horizon** (15m - 4H bars, 10-day holding period).
-   **Too Slow for HFT**: We don't need Co-Location or FPGAs. We trade on 15-minute closes.
-   **Too Small for Banks**: A 40 Basis Points (BPS) edge on limited liquidity (reversion) is not scalable for a $10B fund. But for a **Retail/Prop Account** ($10k - $1M), the liquidity is infinite.
-   **Conclusion**: We are essentially providing **Structural Liquidity** to the market—fading the exhaustion of High-Frequency Trading momentum runs and front-running the re-balancing of Macro funds.

### 3. The Edge vs "Dumb" Retail
If 95% of retail traders lose money, why is this safe?
1.  **Information Asymmetry**: Retail trades the *Price* (Reactive). They use Relative Strength Index (RSI) on EURGBP. We trade the *Index* (Proactive). We buy when retail panic-sells, because we see the Group of 11 (G11) Network holding firm.
2.  **Complexity Barrier**: Calculating a live Group of 11 (G11) Geometric Index requires infrastructure (Data Engineering) that 99% of retail traders lack. They literally *cannot see* the signal we are trading.
3.  **The Dual Premium (Patience vs. Reaction)**:
    -   **4H Strategy (Macro)**: We harvest the **Patience Premium**. We hold for 10 days (Structure) while scalp-traders get shaken out by noise.
    -   **15m Strategy (Micro)**: We harvest the **Reaction Premium**. We use the 10-Day Truth to identify when a 1-hour spike is "Fake News." We fade the intraday hysteria with the confidence of the structural anchor. Retail chases the spike; we short it because the Anchor didn't move.

### 1.C. The Multi-Asset Armor: Group of 11 (G11) Network (Phase 93)
To reduce fiat-only bias, the index includes **Gold (XAU)**, **Silver (XAG)**, and **Brent (XBR)** as structural anchors. The current audited comparison is a **three-way ablation** (G8 vs G8+metals vs G11) on EURGBP (2018–2026).

-   **Objective**: Triangulate fiat value against hard assets and energy.
-   **Composition**: XAU, XAG, XBR are included in the production basket.
-   **Latest Audit (Energy Ablation)**: EURGBP cumulative PnL: Fiat-only **-3,685.85 BPS**, Metals **-3,908.61 BPS**, Metals+Energy **-3,620.03 BPS** (energy is modestly less negative vs fiat in this run).

![Multi-Asset Impact](assets/irs/irs_energy_comparison.png)
*Figure 1: Energy ablation for EURGBP (LSQ, 1H). No broad uplift is claimed; results are modest and noisy.*

### 1.D. Data Provenance & Logistics (The Data Stack)
To ensure the integrity of the **Group of 11 (G11)** network, the strategy utilizes a cross-repository data architecture. 

#### 1. Signal Generation Layer (OHLC Features)
- **Primary Source**: `/Users/danielfisher/repositories/titan/data/ml/features_ohlc_realistic/`
- **Transformation Engine**: `scripts/build_realistic_ohlc.py`
- **Logic**: This script consumes raw tick data from the sibling repository (see below) and resamples it into **15-minute Realistic Bars**. These bars include separate bid/ask OHLC columns to prevent look-ahead bias and ensure accurate execution modeling (Entry at Close, Exit at Bid/Ask).
- **IRS Settings (Current)**: `IRS_INDEX_MODE="lsq"`, `IRS_LOO_SCOPE="usd_only"`, `IRS_MIN_GAP_BPS=25.0`, `IRS_MAX_FFILL_BARS=4`.

#### 2. Ground Truth Layer (Raw Tick Stream)
- **Global Path**: `/Users/danielfisher/repositories/forex-directional-forecasting/data/tick/`
- **Local Fallback (Priority Assets)**: `/Users/danielfisher/repositories/titan/data/tick/` (e.g., XBR/Oil) or `/Users/danielfisher/repositories/titan/data/[pair]/` (e.g., EURUSD).
- **Format**: `.parquet` (Raw millisecond-stamped bid/ask ticks).
- **Role**: This is the "Ground Truth" used for **Latency Sensitivity Audits**. Most historical tick evaluation remains in the sibling `forex-directional-forecasting` repository to keep the `titan` workspace nimble.

#### 3. Ingestion Pipeline
- **Download Utility**: Raw data is ingested via the sibling repository's `src.pipeline.download` module.
- **Example (Silver)**: `python -m src.pipeline.download --pair XAGUSD --start 2018 --end 2026`
- **Processing Flow**: `HistData (Ticks) -> Sibling Repo (Raw Parquet) -> Titan Repo (Realistic OHLC Features)`. 
- **Verification**: Data for all 11 nodes (including Gold - XAU, Silver - XAG, and Brent - XBR) should be audited for synchronicity to prevent signal lag.

## 2. Core Thesis: Network Equilibrium & The Ghost Price
The FX market is not a collection of isolated pairs, but a **Global Liquidity Network**. In this network:
1.  **Direct Observation**: The price you see on your terminal for EURGBP.
2.  **The "Ghost" Price (Index Anchor)**: The price implied by the aggregate of all other paths (EURUSD, GBPUSD, EURJPY, GBPJPY, etc.).

### Theory of Stationary Gaps
If the market were perfectly efficient at every millisecond, the *Market Price* and the *Ghost Price* would be perfectly synchronized. However, due to execution lags, liquidity pockets, and idiosyncratic news, the "rubber band" between them stretches. Because the underlying indices represent the **Broad Sentiment** of the world towards a currency, the Market Price eventually collapses back towards this "equilibrium anchor."

### Visual Proof 1: The Stationary Oscillator
Observation: The Index Gap does not trend. It oscillates around a structural mean, providing a bounded trade space that Random Walk price action lacks.
![Oscillator Validation](assets/irs/oscillator_validation.png)
*Figure 2: The Index Gap (Purple) oscillates within a bounded range [-50, +50] Basis Points (BPS), while the Raw Price (Blue) trends indefinitely. This Stationarity is the source of the alpha.*

### Visual Proof 2: The 15-Minute Intraday Snap
By observing a 15-minute intraday event, we can see how the strategy harvests local noise. The market price spikes away from the global anchor (The Stretch), pushing the 15m Z-Score to extreme structural tension ($|Z| > 3.0$ in this example). Because the global network remains stable, the price rapidly "snaps" back to equilibrium within a few hours.

![15-Minute Snap Example](assets/irs/snapback_event.png)
*Figure 3: Example intraday snap (EURGBP). A 15-minute spike away from the global anchor reverts as Z returns toward zero.*

## 2.B. Mathematical Foundation (Stationarity Audit)
Before trusting the "Ghost Price", we audited its statistical properties over 2018–2026. The results confirm the core thesis: **The Gap is Stationary, but Drifts.**

### 1. Statistical Proof (Phase 100)
| Metric | Value | Verdict | Implication |
| :--- | :--- | :--- | :--- |
| **Augmented Dickey-Fuller (ADF) P-Value** | **0.0075** | **Stationary** | The gap *eventually* closes (Rejects Random Walk at 99%). |
| **Hurst Exponent** | **0.3952** | **Mean Reverting** | Price action is anti-persistent (Clean Reversion). |
| **Kwiatkowski-Phillips-Schmidt-Shin (KPSS) Test** | 0.0100 | Non-Stationary | Shows signs of structural breaks/regime shifts. |

### 2. The "Slow Drift" Reality (Half-Life)
- **Estimated Half-Life**: **503.8 Days**.
- **The Danger**: While the gap is stationary, the "Mean" itself drifts slowly due to macro-economic inflation differentials.
- **The Solution**: This mathematically justifies our use of the **20-Day Rolling Z-Score** (Phase 98).
    - Trading the *Raw Gap* (level) requires holding for ~1.4 years (503.8 days).
    - Trading the *Z-Score* (local deviation) allows us to capture the mean-reversion *around the drifting mean* with a holding period of ~10 days.

### Visual Audit: Stationarity vs Drift
![Stationarity Audit](assets/irs/stationarity_audit.png)
*Figure 4: Structural Stationarity Analysis (2018–2026). The Index Gap is statistically mean-reverting, with slow macro drift normalized via rolling 20-day windows.*

## 3. Step-by-Step Implementation

### Step 1: Synthetic Index Construction (The "Global Truth")
The core innovation of Titan is the **G11 Global Asset Network**. Instead of valuing a currency against just one other currency (which is noisy), we value it against the *entire world*.

#### A. The Topology
We use a graph where every node is connected to every other node.
- **Fiat Nodes (8)**: USD, EUR, GBP, JPY, AUD, CAD, CHF, NZD
- **Commodity Nodes (3)**: Gold (XAU), Silver (XAG), Brent (XBR)

```text
                           [EUR] === [GBP]
                             |         |
  [JPY] === [USD Center] === [AUD] === [XAU Gold] === [XAG Silver]
    |                        |
  [CHF] -- [NZD]           [CAD] === [XBR Brent]
```

#### B. The Algorithm (LSQ + Geometric Mean)
To find the "True Value" of a node (e.g., EUR), we solve for currency **units** in log space using a least-squares system across all available pairs (USD anchored), then compute each index as the geometric mean of implied cross rates.

**Pseudo-Code Logic (Simplified):**
```python
def compute_global_truth_lsq(prices, exclude_pair=None):
    # Build equations: log(price_base/quote) = log(unit_base) - log(unit_quote)
    equations = []
    for pair in prices.columns:
        if pair == exclude_pair:
            continue
        base, quote = parse_pair(pair)
        equations.append((base, quote))

    # Anchor USD = 1.0 (log = 0), solve least squares per timestamp
    units = solve_lsq_log_units(prices, equations, anchor="USD")

    # Geometric mean of implied cross rates
    indices = {}
    for a in active_assets(units):
        log_rates = [np.log(units[a] / units[b]) for b in active_assets(units) if b != a]
        indices[f"{a}_INDEX"] = np.exp(np.nanmean(log_rates, axis=0))
    return indices
```

**Implementation Notes (Current):**
- `index_mode="lsq"` in production; `index_mode="usd_legs"` is the baseline comparator.
- `loo_scope="usd_only"` in production (USD pairs use LOO); audits also test `loo_scope="all"`.
- Pair inputs are limited to the 17 mapped pairs in `IRSGenerator.pair_map`.

> [!NOTE]
> **Structural Redundancy (Current Audit)**: LSQ indices remain highly correlated with USD-leg baselines for majors (corr ~0.984–0.992), while metals/energy are effectively identical (corr ~1.00). Disagreement windows are rare (~0–1.6% of bars), and are the focus for divergence analysis.

#### C. Why This Works
By including **Brent Crude (Brent - XBR)** in the basket:
1.  Titan calculates `CAD/XBR`.
2.  If Oil (`XBR`) collapses, `CAD/XBR` *should* rise (denominator drops).
3.  If `CAD` falls in sympathy, `CAD/XBR` stays flat.
4.  The `CAD_Index` correctly reflects that CAD is weak *because* Oil is weak.
5.  If `USDCAD` hasn't moved yet, the gap opens. **Signal Generated**.

#### D. Data Integrity & Coverage Logic (Phase 106+)
The production generator enforces a **common-data mask** across required pairs to avoid mixed-timestamp indices. This is a **strict intersection** approach, not a loose `nanmean` aggregation.

- **Strict Intersection**: If any required pair is missing on a bar, indices are set to `NaN` for that bar.
- **Coverage Checks**: Pairs with **0% coverage** raise an error; pairs below **40%** coverage emit a warning.
- **Fallback**: If LSQ index coverage falls below **20%**, the generator can fall back to USD-leg indices.
- **Zero-Bias Policy**: `NaN` indices yield `NaN` Z-scores, which never satisfy entry criteria (no trade).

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
    $$Gap = \ln(0.8550) - \ln(0.8502) \approx +0.0056 \text{ (56 Basis Points - BPS Overvalued)}$$
    - **Action**: The strategy looks at the Z-Score of this Gap. If $Z > 2.0$, we **Short EURGBP** expecting it to snap back to 0.8502.

The **Index Gap** (Primary Feature) is the log-divergence between the market price and the theoretical price.

$$Gap = \ln(Market\_Price) - \ln(Theoretical\_Price)$$

### Step 3: Normalization & Stationarity (Z-Score)
To generate actionable signals, we convert the raw gap into a **Rolling Z-Score**.

1. **Window**: 20-day rolling lookback, expressed in bars: `z_window = 20 days * 24 / timeframe_hours` (e.g., 4H → 120 bars; 15m → 1920 bars).
2. **De-meaning**: The gap is de-meaned to remove long-term structural offsets.
3. **Calculation**: $Z = \frac{Gap - \mu_{rolling}}{\sigma_{rolling}}$
4. **Min Periods**: Rolling mean/std require at least **25%** of the window (`min_periods = z_window // 4`).
5. **Range**: Z is unbounded and bi-directional; empirically it clusters within roughly $[-3, +3]$.

### Step 4: Signal Generation (The "Rubber Band" Entry)
- **Long Entry**: Triggered when $Z < -2.0$ (Pair is undervalued relative to its indices).
- **Short Entry**: Triggered when $Z > 2.0$ (Pair is overvalued relative to its indices).
- **Gap Floor**: Entry requires `|Gap| >= 25 BPS` (computed as `Gap_BPS = 10,000 * (ln(Market) - ln(Theory))`).

### Step 5: Dynamic Exit (Reversion)
The strategy does not use fixed targets. It exits when the structural mispricing is resolved.
- **Exit Logic**: Close position when $Z$ crosses back to **0.0** (Fair Value).

## 6. Experimental: Kalman Innovation Deviations (5m)
We tested an alternative deviation signal based on a **state-space (Kalman) filter** applied to the log-gap between observed price and the LSQ theory price.

**Method (per pair):**
1. Compute the LSQ theory price and log-gap: `gap = log(price) - log(theory)`.
2. Run a 1D random-walk Kalman filter on the gap.
3. Use the **normalized innovation** (surprise) as the deviation score.

**Current finding (exploratory, 5m):**
Using **exceedance events** (|innovation| > 0.5) over a **12h horizon**, the 5m trajectories show **asymmetric drift**:
- High exceedances tend to drift upward.
- Low exceedances tend to drift downward.

This is **promising**, but not production-ready:
- Exceedance events **overlap** (not independent).
- Sample size decays quickly at 15m/1h.
- No statistical confidence bands are included yet.

**Artifacts:**
- Plot script: `scripts/plot_irs_z_cross_trajectories.py`
- Latest 5m plot: `docs/assets/irs_z_cross_trajectories_5m.png`
- **Timeframe Scaling**: Validated at 4H (Macro), 1H (Intermediate), and 15m (Aggressive) horizons.

## 4. Quantitative Metrics (Mean Reversion Kinetics)
To answer "How real is this?", we quantified the structural properties of the gap:

- **Half-Life (Gap Level)**: **503.8 days** (from 2018–2026 stationarity audit).
- **Time Spent Beyond 2σ**: **2.52%** of bars (rare extremes).
- **Implication**: The **raw gap** reverts slowly, while the **Z-score** captures local deviations around a drifting mean.

## 5. Execution Model (Current)
The production system is **rule-based**: IRSGenerator produces Z-score signals, and positions are opened at $|Z|>2$ with a **25 BPS gap floor** and closed when $Z$ crosses **0.0**. ML gating is **not active** in the current rule-based setup. If reintroduced, model training lives in `src/api/build_model.py` (LightGBM) and `src/forge/train.py` (LightGBM/CatBoost).

## 6. Robustness & Coverage
- **LOO Scope**: Production uses `loo_scope="usd_only"` for USD pairs; audits also run `loo_scope="all"` for stress-testing.
- **Common-Data Mask**: Strict intersection of required pairs per bar; missing data yields `NaN` and no trade.
- **Coverage Thresholds**: 0% coverage → error; <40% coverage → warning; LSQ coverage <20% → optional fallback to USD legs.
- **Coverage Report (15m realistic OHLC)**: strict intersection across `pair_map` inputs is **83.1%** (2018–2026). See `docs/irs_coverage_summary.csv`, `docs/assets/irs/irs_coverage_pairs.png`, and `docs/assets/irs/irs_coverage_equation_count.png`.
- **Residual Audit Summary (2022–2026)**:
  - **Majors Corr (LSQ vs USD)**: ~0.984–0.992
  - **Disagreement Rate**: ~0–1.6% of bars
  - **Top 1% residual windows**: LSQ accuracy **51.22%** vs USD **47.12%**

## 7. Performance & Audit Results (Production-Parity V3)
**Scope**: 15m, OOS 2024–2026, cost-adjusted (1.0 BPS round-turn), strict intersection of **13 Z-series** (76.9% coverage; 58,264 bars).  
**Production-Safe Filters**: News entry block ±30m around high-impact events; weekend entry block Fri 20:00 → Sun 21:00 UTC (no forced exits).  
**Note**: Current news calendar is `data/news_calendar_2025.csv`, so news gating only applies where calendar coverage exists.
**Inputs**: 17 pairs loaded (XTI excluded).  

| Signal Type | Samples | Accuracy | Total Net BPS | Avg Net / Trade | Avg Duration |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Both (LSQ + USD agree)** | 714 | 68.35% | -1,284.8 | -1.80 | 83.7 bars |
| **USD-Only** | 91 | 34.07% | -2,691.0 | -29.57 | 15.0 bars |
| **LSQ-Only** | 91 | 38.46% | +442.5 | +4.86 | 22.2 bars |

**Interpretation**: Consensus is accurate but negatively skewed; LSQ-only divergence is the only positive net contributor in this audit.

## 8. Latency Sensitivity (Tick Audit)
**Methodology**: Tick-level replay for EURGBP, GBPUSD, AUDUSD across 15m / 60m / 4H signals.  
**Result**: 15m edge decays within **5–15 minutes**, 60m edge decays after **~60 minutes**, 4H signals tolerate **~60–120 minutes** of lag.

![Multi-Pair Latency Audit](assets/irs/multi_pair_latency_audit.png)
*Figure 5: Multi-pair latency decay (tick audit).*

## 9. Forensic Verification & Audit Scripts
- **Residual Alpha Audit**: [`scripts/audit_irs_residual_alpha.py`](./../scripts/audit_irs_residual_alpha.py) - LSQ vs USD drift.
- **Rule-Based Correlation Audit**: [`scripts/audit_irs_rule_based.py`](./../scripts/audit_irs_rule_based.py) - LSQ vs USD correlation and signal counts.
- **V3 Production-Parity Audit**: [`scripts/audit_hifi_irs_v2_parity.py`](./../scripts/audit_hifi_irs_v2_parity.py) - OOS performance with costs and strict intersection.
- **Energy Ablation**: [`scripts/audit_irs_energy_ablation.py`](./../scripts/audit_irs_energy_ablation.py) - G8 vs metals vs G11 comparison.
- **Coverage Report**: [`scripts/report_irs_coverage.py`](./../scripts/report_irs_coverage.py) - Per-pair coverage and equation-count diagnostics.
- **Full Alpha Thesis**: [IRS Alpha Thesis](./IRS_ALPHA_THESIS.md).

## 10. Component Map
- **Generator**: [`src/strategy/irs_generator.py`](./../src/strategy/irs_generator.py)
- **Risk Engine (Production)**: [`src/core/risk_engine.py`](./../src/core/risk_engine.py)
- **Construction**: [`scripts/build_currency_indices.py`](./../scripts/build_currency_indices.py)
- **Open-High-Low-Close (OHLC) Builder**: [`scripts/build_realistic_ohlc.py`](./../scripts/build_realistic_ohlc.py)
- **Forensic Audit**: [`scripts/debug_irs_spike.py`](./../scripts/debug_irs_spike.py)
- **Configuration**: [`src/core/ftmo_config.py`](./../src/core/ftmo_config.py)
