# Titan Feature Dictionary

This document provides a comprehensive breakdown of the 66 features used by the Titan Micro-Scalping model. Features are grouped by the specific market dynamic they are designed to capture.

## 1. Temporal & Session Context
Captures time-dependent liquidity and volatility regimes.

| Feature | Description |
| :--- | :--- |
| `hour_of_day` | **#2 Most Important**. Captures session-specific volatility (Tokyo, London, NY) and liquidity depth. |
| `day_of_week` | Captures weekly patterns (e.g., Monday range setting, Friday profit taking). |

## 2. Volatility & Range Structure
Measures the magnitude and "shape" of price action.

| Feature | Description |
| :--- | :--- |
| `rv_15m` | Realized Volatility: (High - Low) / Close * 10,000. Measure of current bar intensity. |
| `vol_24h` | **#6 Most Important**. Rolling standard deviation of returns over 24 hours. |
| `vol_acceleration` | Ratio of 15m volatility to 1h volatility. Highlights sudden relative spikes. |
| `vol_term_structure` | Ratio of 15m volatility to 4h volatility. Measures regime shift intensity. |
| `vol_slope_1h` | The rate of change in volatility over the last hour. |
| `atr_14` | **#4 Most Important**. Average True Range. Standard measure of price excursion. |
| `range_1h` | The total pip-range covered in the last hour. |
| `range_compression_ratio` | **#10 Most Important**. Current range relative to the 48-hour median. |
| `bars_since_spike` | **#7 Most Important**. Count of 15m bars since the last 2.5x volatility spike. Resets to 1 immediately on a new spike event. |

## 3. Directional Momentum & Returns
Captures the velocity and consistency of price movement.

| Feature | Description |
| :--- | :--- |
| `log_ret` | 15-minute log return. The raw directional input. |
| `log_ret_norm` | Log return divided by realized volatility. "Volatility-adjusted" direction. |
| `roc_1h` / `4h` | Rate of Change over 1h and 4h horizons. |
| `roc_1h_norm` | Rate of Change (1h) normalized by volatility. |
| `cum_log_ret_reset` | Cumulative log returns that **reset to 1** when price direction (sign of return) flips. Measures current trend magnitude. |
| `dir_cum_sum_reset` | **#3 Most Important**. Count of consecutive bars moving in the same direction. Resets to 1 when direction flips. |
| `persistence_8` / `16` | Directional consistency score. Signs summed over 8/16 bars. |

## 4. Efficiency & Trend Quality
Differentiates between productive "trends" and noisy "chop".

| Feature | Description |
| :--- | :--- |
| `efficiency_ratio_30m` | **#1 Most Important**. Abs(Net Change) / Sum(Abs Changes). High = trending, Low = chopping. Primary filter for alpha quality. |
| `efficiency_ratio_2h` | Same as above for longer horizons. |

## 5. Mean-Reversion & Distance
Measures how far price has "overextended" from its mean levels.

| Feature | Description |
| :--- | :--- |
| `dist_sma50` / `200` | Distance from the 50 and 200-period Simple Moving Averages. |
| `vwap_dist_norm` | Normalized distance from the 8-hour Volume Weighted Average Price proxy. |
| `rsi_14` | Relative Strength Index (Standard). Measures overbought/oversold conditions. |
| `rsi_7` | Faster RSI for short-term mean-reversion signals. |

## 6. Microstructure & Skew
Analyzes the internal structure of the candlestick bars.

| Feature | Description |
| :--- | :--- |
| `wick_skew` | (Upper Wick - Lower Wick) / Range. Measures intra-bar rejection and imbalance. |
| `close_pos_15m` | Relative position of the close within the High-Low range. (0 = Bottom, 1 = Top). |
| `up_down_tick_ratio` | Ratio of tick volume on up-moves vs. down-moves. Volume-proxy for intensity. |

## 7. Recency & Memory
Measures the distance from recent extremes.

| Feature | Description |
| :--- | :--- |
| `bars_since_high_2h` | Count of bars since a new relative high was set. |
| `bars_since_low_2h` | Count of bars since a new relative low was set. |

## 8. Survival Statistics
The most advanced "no-leakage" execution features.

| Feature | Description |
| :--- | :--- |
| `avg_dur_5bps` | **#5 Most Important**. Rolling average time (in bars) it took previously for price to move 5 bps. |
| `avg_dur_3bps` | **#8 Most Important**. Same as above for 3 bps excursions. |

## 9. Efficiency Memory (New)
To give the model a sense of trend "persistence" and "decay", we have replaced the legacy lagged momentum features with memory depth for the **Efficiency Ratio**. 

1.  **`efficiency_ratio_30m_lag1-10`**
2.  **`efficiency_ratio_2h_lag1-10`**

This shift ensures the model focuses on the **quality of the move** over time, rather than just raw price magnitude.
