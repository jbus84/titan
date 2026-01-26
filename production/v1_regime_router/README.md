# Titan Regime-Router (Production V1)
**Date Locked**: 2026-01-26
**Status**: DEPLOYMENT READY

## Overview
This is the restored "Regime-Router" architecture for the Titan Strategy. It uses a fleet of **5 Specialist Models**, each trained on a specific Pair/Regime combination, to filter trades.

## Performance
*   **2025 (OOS)**: **+2,562 Net BPS** (53.5% WR, 2346 Trades)
*   **2024 (Robustness)**: **+898 Net BPS** (56.5% WR, 382 Trades)

## The Fleet (Models)
The router logic gates trades based on the detected market regime (from `avg_dur_5bps`/`3bps`).
1.  **EURGBP (MeanRev)** @ Threshold 0.50
2.  **EURUSD (HighVel)** @ Threshold 0.505
3.  **EURUSD (MeanRev)** @ Threshold 0.575
4.  **GBPUSD (HighVel)** @ Threshold 0.50
5.  **USDJPY (SlowDiff)** @ Threshold 0.515

## How to Run
To audit or deploy this specific version:

```bash
# Run the audit script
python3 audit_v1.py
```

To retrain the models (only if needed):
```bash
python3 train_v1.py
```

## Dictionary
*   **High Velocity**: fast trends.
*   **Mean Reversion**: bound rotation.
*   **Slow Diffusion**: slow drift.
*   **Sticky Chop**: (Avoided/Filtered).
