
# Titan Feature Dictionary (Structural Standard)

This document groups the 66 active features used by the Titan Structural Specialist models ($N=25$). The rankings reflect the **2025 Feature Importance Audit**.

## 1. Structural Drivers (Tier 1)
The primary decision engines for the Swing ($N=25$) models. They measure "Elasticity" from the mean.

| Feature | Importance | Description |
| :--- | :--- | :--- |
| `dist_sma50` | **#1 (10.9%)** | Distance from the 50-period SMA. Theoretically captures medium-term overextension. |
| `dist_sma200` | **#2 (9.3%)** | Distance from the 200-period SMA. The "Global Anchor" for mean reversion. |
| `vwap_dist_norm` | **#4 (5.2%)** | Distance from VWAP-proxy normalized by ATR. Captures intra-day value gaps. |

## 2. Volatility & Timing (Tier 1)
Features that tell the model *when* to execute.

| Feature | Importance | Description |
| :--- | :--- | :--- |
| `hour_of_day` | **#3 (8.8%)** | Session logic (London/NY Open). Critical for liquidity timing. |
| `vol_24h` | **#5 (7.7%)** | Daily volatility context. Used to scale expectations. |
| `bars_since_spike` | **#6 (6.9%)** | Time decay since the last volatility shock. Models use this to avoid entering during turbulence. |

## 3. Momentum & Lags (Tier 2)
Used primarily by Scalp ($N=5$) models, but provide "Micro-Confirmation" for Swing models.

| Feature | Importance | Description |
| :--- | :--- | :--- |
| `cum_log_ret_reset_lag4` | Top 10 | Lagged momentum echo from 1 hour ago. |
| `efficiency_ratio_2h` | Top 15 | Measures the "cleanness" of the trend. High = Linear, Low = Choppy. |
| `rsi_7` | Top 15 | Fast RSI. Used to identify immediate exhaustion points. |

## 4. Other Core Metrics
| Feature | Function |
| :--- | :--- |
| `avg_dur_5bps` | **Regime Gate**. The master speedometer used to route trades to the correct specialist. |
| `atr_14` | Normalizer. Used to convert price diffs into "Structural Units". |
| `wick_skew` | Micro-structure. Measures intra-bar rejection (Pin bars). |

**Note**: All features are calculated with 100% parity between the Polars training engine and the Pandas inference API.
