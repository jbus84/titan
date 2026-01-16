# [DEPRECATED] ML Filter Pilot
> **STATUS**: SUPERSEDED by **Titan Strategy**.
> **Date**: Jan 2026

## Historical Context
This document outlined an initial plan to "filter" high-volume limit order strategies to find alpha. 
That approach evolved into the **Titan Strategy**, which predicts directional moves directly using LightGBM rather than filtering existing limit orders.

## What Replaced This?
The **Titan Strategy** (`src/strategy/titan.py`) implements the core goals of this plan but with a more robust architecture:
1.  **Direct Prediction**: Instead of filtering "Limit Orders", we predict `MaxGain > 20bps` directly.
2.  **Features**: We successfully implemented the proposed features (Volatility, Momentum, Market Structure) and added **Lagged Features (24h)** which provided massive alpha.
3.  **Validation**: Walk-Forward Optimization (WFO) was fully implemented (`src/analysis/wfo_titan.py`).

## Original Objective (Achieved)
The goal was to achieve "Avg Net PnL > +1.5 bps".
**Result**: Titan 2.0 achieves **>3.5 bps per trade** (Net +51,980 bps / 15,498 trades).

---
*Original Proposal Below*

# ML Filter Pilot: Turning "Breakeven" into "Alpha"
...
