# ML Filter Pilot: Turning "Breakeven" into "Alpha"

## Objective
Convert high-volume, near-breakeven candidate pools (EURUSD/GBPUSD Limit Strategies) into high-Sharpe strategies by filtering out probable losers using a LightGBM classifier.

## Candidate Pools (Deep Liquid)
These strategies provide massive training data with ~0 bps Net PnL (Cost Included):
1. **EURUSD Buy Limit 7bps**: ~6,000 trades/yr, Net -0.22 bps.
2. **EURUSD Sell Limit 7bps**: ~5,800 trades/yr, Net -0.21 bps.
3. **GBPUSD Buy Limit 9bps**: ~4,900 trades/yr, Net -0.18 bps.

**Target**: Filter ~30-40% of trades to achieve Receiver Operating Characteristic (ROC) > 0.55 and Avg Net PnL > +1.5 bps.

## Modeling Strategy

### 1. The Target
Binary Classification: `Target = 1 if Net_PnL > 0 else 0`.
*Refinement*: We might test `Target = 1 if Net_PnL > 0.5 bps` to target stronger wins.

### 2. Feature Engineering (The "Alpha")
We don't need to predict price; we only need to predict *regime failure* (why a limit order fails).
*   **Volatility State**: ATR, Bollinger Band Width. (Limit orders hate accumulation of volatility).
*   **Momentum**: RSI, ROC, MACD. (Don't fade a strong breakout).
*   **Market Microstructure**: Tick count, recent spread (if available), acceleration.
*   **Time**: Hour of day, Minute of hour (catch flow reversals).
*   **Correlations**: Gold/Oil correlation features (if data aligned).

### 3. Model Architecture
*   **Algorithm**: LightGBM (Fast, handles varying scales well).
*   **Validation**: Walk-Forward Optimization (Rolling Window).
    *   Train 2 years, Test 1 year.
    *   No standard K-Fold CV (respect time series).

## Implementation Roadmap

### Phase 1: Data Extraction
Script: `src/ml/extract_candidates.py`
*   Run the Limit Strategy (e.g., EURUSD 7bps).
*   Save every single trade entry (Timestamp, Direction) + Outcome (PnL) to `data/ml/candidates_eurusd.parquet`.

### Phase 2: Feature Generation
Script: `src/ml/build_features.py`
*   Load 15m bars for EURUSD.
*   Compute technical indicators for every timestamp in the candidate list.
*   Merge features with candidate outcomes.

### Phase 3: Training & Validation
Script: `src/ml/train_filter.py`
*   Split Train/Test.
*   Train LightGBM.
*   Evaluate: Precision at Top K% (e.g., if we take top 50% confidence trades, what is the PnL?).

### Phase 4: Production
*   Integrate model into `LimitOrderBacktest` to filter live signals.
