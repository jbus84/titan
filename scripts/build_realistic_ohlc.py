#!/usr/bin/env python3
"""
Build Realistic OHLC Bars from Tick Data

Creates 15-minute bars with separate BID and ASK OHLC columns for 
accurate execution modeling:
- BUY: Entry at ask_close, Exit when bid reaches target
- SELL: Entry at bid_close, Exit when ask reaches target
"""

import os
import sys
import glob
import polars as pl
import numpy as np
from datetime import datetime

# Config
TICK_ROOT = "/Users/danielfisher/repositories/forex-directional-forecasting/data/tick"
OUTPUT_DIR = "data/ml/features_ohlc_realistic"
PAIRS = ["USDJPY", "EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF", 
         "EURGBP", "EURJPY", "EURCHF", "GBPCAD", "AUDCAD", "NZDCAD", "AUDNZD"]
BAR_INTERVAL = "15m"


def build_ohlc_for_pair(pair: str) -> pl.DataFrame:
    """Build realistic OHLC from tick data for a single pair."""
    tick_files = sorted(glob.glob(os.path.join(TICK_ROOT, pair, f"{pair}_*_ticks.parquet")))
    
    if not tick_files:
        print(f"  No tick files found for {pair}")
        return None
    
    print(f"  Found {len(tick_files)} tick files for {pair}")
    
    all_bars = []
    for tf in tick_files:
        try:
            df = pl.read_parquet(tf).sort("timestamp")
            
            # Ensure required columns
            if 'bid' not in df.columns or 'ask' not in df.columns:
                print(f"    Skipping {tf}: Missing bid/ask columns")
                continue
            
            # Resample to 15-minute bars
            bars = df.group_by_dynamic(
                "timestamp", 
                every=BAR_INTERVAL,
                closed="left",
                label="left"
            ).agg([
                # BID OHLC (for BUY exit - we exit by selling at BID)
                pl.col("bid").first().alias("bid_open"),
                pl.col("bid").max().alias("bid_high"),
                pl.col("bid").min().alias("bid_low"),
                pl.col("bid").last().alias("bid_close"),
                
                # ASK OHLC (for SELL exit - we exit by buying at ASK)
                pl.col("ask").first().alias("ask_open"),
                pl.col("ask").max().alias("ask_high"),
                pl.col("ask").min().alias("ask_low"),
                pl.col("ask").last().alias("ask_close"),
                
                # MID (for compatibility with existing features)
                pl.col("mid").last().alias("mid_close") if "mid" in df.columns else ((pl.col("bid") + pl.col("ask")) / 2).last().alias("mid_close"),
                
                # Spread stats
                pl.col("spread").mean().alias("avg_spread") if "spread" in df.columns else (pl.col("ask") - pl.col("bid")).mean().alias("avg_spread"),
                
                # Volume (tick count)
                pl.len().alias("tick_count")
            ])
            
            all_bars.append(bars)
            
        except Exception as e:
            print(f"    Error processing {tf}: {e}")
    
    if not all_bars:
        return None
    
    # Combine and sort
    combined = pl.concat(all_bars).sort("timestamp")
    
    # Add traditional OHLC columns for compatibility (using MID)
    combined = combined.with_columns([
        pl.col("mid_close").alias("close"),
        # Approximate high/low from mid (between bid_high and ask_high)
        ((pl.col("bid_high") + pl.col("ask_high")) / 2).alias("high"),
        ((pl.col("bid_low") + pl.col("ask_low")) / 2).alias("low"),
        ((pl.col("bid_open") + pl.col("ask_open")) / 2).alias("open"),
    ])
    
    return combined


def compute_features(df: pl.DataFrame) -> pl.DataFrame:
    """Compute trading features from OHLC data."""
    
    # Returns (using mid_close for feature calculation)
    df = df.with_columns([
        (pl.col("mid_close").pct_change()).alias("ret_1"),
        (pl.col("mid_close").log().diff()).alias("log_ret")
    ])
    
    # Resettable Cumulative Features (Reset on sign change)
    # 1. Create Sign Groups
    df = df.with_columns([
        (pl.col("log_ret").sign().cast(pl.Int32).fill_null(0)).alias("_sign")
    ])
    df = df.with_columns([
        (pl.col("_sign") != pl.col("_sign").shift(1)).fill_null(True).cum_sum().cast(pl.Int64).alias("_sign_group")
    ])
    
    # 2. Compute Cumulative Metrics within Groups
    df = df.with_columns([
        (pl.col("log_ret").cum_sum().over("_sign_group") * 10000).alias("cum_log_ret_reset"),
        (pl.int_range(1, pl.len() + 1).over("_sign_group")).alias("dir_cum_sum_reset")
    ])

    # Volatility features
    df = df.with_columns([
        (pl.col("ret_1").rolling_std(window_size=4) * 10000).alias("vol_1h"),
        (pl.col("ret_1").rolling_std(window_size=16) * 10000).alias("vol_4h"),
        (pl.col("ret_1").rolling_std(window_size=96) * 10000).alias("vol_24h"),
    ])
    
    # Momentum
    df = df.with_columns([
        pl.col("mid_close").pct_change(n=4).alias("roc_1h"),
        pl.col("mid_close").pct_change(n=16).alias("roc_4h"),
    ])
    
    # RSI
    delta = pl.col("mid_close").diff()
    gain = pl.when(delta > 0).then(delta).otherwise(0)
    loss = pl.when(delta < 0).then(-delta).otherwise(0)
    
    df = df.with_columns([
        gain.rolling_mean(window_size=14).alias("avg_gain"),
        loss.rolling_mean(window_size=14).alias("avg_loss"),
    ])
    
    df = df.with_columns([
        (100 - 100 / (1 + pl.col("avg_gain") / (pl.col("avg_loss") + 1e-10))).alias("rsi_14")
    ])
    
    # SMA distances
    df = df.with_columns([
        pl.col("mid_close").rolling_mean(window_size=50).alias("sma_50"),
        pl.col("mid_close").rolling_mean(window_size=200).alias("sma_200"),
    ])
    
    df = df.with_columns([
        ((pl.col("mid_close") - pl.col("sma_50")) / pl.col("sma_50")).alias("dist_sma50"),
        ((pl.col("mid_close") - pl.col("sma_200")) / pl.col("sma_200")).alias("dist_sma200"),
    ])
    
    # Additional features
    df = df.with_columns([
        ((pl.col("high") - pl.col("low")) / pl.col("mid_close") * 10000).alias("range_1h"),
        ((pl.col("high") - pl.col("low")) / pl.col("mid_close") * 10000).alias("rv_15m"),
    ])

    # 4. VOLATILITY SHAPE & ACCELERATION
    df = df.with_columns([
        (pl.col("rv_15m") / (pl.col("vol_1h") + 1e-6)).alias("vol_acceleration"),
        (pl.col("rv_15m") / (pl.col("vol_4h") + 1e-6)).alias("vol_term_structure")
    ])

    # 5. DIRECTIONAL EFFICIENCY (Chop vs Trend)
    # ER = abs(total_change) / sum(abs_returns)
    df = df.with_columns([
        (pl.col("log_ret").abs().rolling_sum(window_size=8)).alias("_sum_abs_ret_2h"),
        (pl.col("mid_close").diff(n=8).abs()).alias("_net_change_2h")
    ])
    df = df.with_columns([
        (pl.col("_net_change_2h") / (pl.col("_sum_abs_ret_2h") * 10000 + 1e-6)).alias("efficiency_ratio_2h")
    ])

    # 6. INTRABAR SKEW & IMBALANCE
    # wick_ratio = (upper_wick - lower_wick) / range
    df = df.with_columns([
        (pl.col("high") - pl.max_horizontal("open", "close")).alias("_upper_wick"),
        (pl.min_horizontal("open", "close") - pl.col("low")).alias("_lower_wick"),
        (pl.col("high") - pl.col("low") + 1e-9).alias("_range")
    ])
    df = df.with_columns([
        ((pl.col("_upper_wick") - pl.col("_lower_wick")) / pl.col("_range")).alias("wick_skew")
    ])

    # 7. RANGE POSITIONING (State)
    df = df.with_columns([
        ((pl.col("mid_close") - pl.col("low")) / (pl.col("high") - pl.col("low") + 1e-9)).alias("close_pos_15m")
    ])

    # 8. VOLATILITY-NORMALIZED DIRECTION
    df = df.with_columns([
        (pl.col("log_ret") / (pl.col("rv_15m") + 1e-6)).alias("log_ret_norm"),
        (pl.col("roc_1h") / (pl.col("vol_1h") + 1e-6)).alias("roc_1h_norm")
    ])

    # 9. TEMPORAL FLAGS
    df = df.with_columns([
        pl.col("timestamp").dt.weekday().alias("day_of_week"),
        pl.col("timestamp").dt.hour().alias("hour_of_day")
    ])

    # 10. RSI-7 (Short Window)
    df = df.with_columns([
        (pl.when(pl.col("log_ret") > 0).then(pl.col("log_ret")).otherwise(0.0)).alias("_gain_7"),
        (pl.when(pl.col("log_ret") < 0).then(pl.col("log_ret").abs()).otherwise(0.0)).alias("_loss_7")
    ])
    df = df.with_columns([
        (100 - 100 / (1 + pl.col("_gain_7").rolling_mean(7) / (pl.col("_loss_7").rolling_mean(7) + 1e-10))).alias("rsi_7")
    ])

    # 10. ATR (Moving up for dependencies)
    df = df.with_columns([
        pl.max_horizontal([
            pl.col("high") - pl.col("low"),
            (pl.col("high") - pl.col("mid_close").shift(1)).abs(),
            (pl.col("low") - pl.col("mid_close").shift(1)).abs()
        ]).rolling_mean(window_size=14).alias("atr_14")
    ])

    # 11. VWAP Distance (Approximate using Typical Price)
    df = df.with_columns([
        ((pl.col("high") + pl.col("low") + pl.col("mid_close")) / 3).alias("_tp")
    ])
    df = df.with_columns([
        (pl.col("_tp").rolling_mean(window_size=32)).alias("_vwap_proxy") # 8 hours approx
    ])
    df = df.with_columns([
        ((pl.col("mid_close") - pl.col("_vwap_proxy")) / (pl.col("atr_14") + 1e-10)).alias("vwap_dist_norm")
    ])

    # 12. Persistence Score (Directional Consistency)
    df = df.with_columns([
        (pl.col("log_ret").sign().rolling_mean(window_size=8)).alias("persistence_8"),
        (pl.col("log_ret").sign().rolling_mean(window_size=16)).alias("persistence_16")
    ])

    # 13. WAVE 2 ADVANCED FEATURES
    # A. Volatility Slope (1h)
    df = df.with_columns([
        ((pl.col("rv_15m") - pl.col("rv_15m").shift(4)) / (pl.col("rv_15m").shift(4) + 1e-6)).alias("vol_slope_1h")
    ])

    # B. Range Compression (Current Range vs Median Range)
    df = df.with_columns([
        (pl.col("range_1h") / (pl.col("range_1h").rolling_median(window_size=48).fill_null(strategy="forward") + 1e-9)).alias("range_compression_ratio")
    ])

    # C. Efficiency Ratio (30m)
    df = df.with_columns([
        (pl.col("log_ret").abs().rolling_sum(window_size=2)).alias("_sum_abs_ret_30m"),
        (pl.col("mid_close").diff(n=2).abs()).alias("_net_change_30m")
    ])
    df = df.with_columns([
        (pl.col("_net_change_30m") / (pl.col("_sum_abs_ret_30m") * 10000 + 1e-6)).alias("efficiency_ratio_30m")
    ])

    # D. Event Recency (Bars Since High/Low 2h)
    # Using 8-bar window (2 hours)
    df = df.with_columns([
        (pl.col("high").rolling_map(lambda s: len(s) - 1 - np.argmax(s), window_size=8)).alias("bars_since_high_2h"),
        (pl.col("low").rolling_map(lambda s: len(s) - 1 - np.argmin(s), window_size=8)).alias("bars_since_low_2h")
    ])

    # E. Up/Down Pressure (Tick Count Ratio)
    df = df.with_columns([
        (pl.when(pl.col("log_ret") > 0).then(pl.col("tick_count")).otherwise(0.0)).alias("_up_ticks"),
        (pl.when(pl.col("log_ret") < 0).then(pl.col("tick_count")).otherwise(0.0)).alias("_down_ticks")
    ])
    df = df.with_columns([
        (pl.col("_up_ticks").rolling_sum(4) / (pl.col("_down_ticks").rolling_sum(4) + 1.0)).alias("up_down_tick_ratio")
    ])

    # F. Time Since Vol Spike
    # Spike = current rv_15m > 2.5x mean
    df = df.with_columns([
        (pl.col("rv_15m") > (pl.col("rv_15m").rolling_mean(96) * 2.5)).cast(pl.Int32).alias("_is_spike")
    ])
    # Accumulate bars since last spike
    df = df.with_columns([
        (pl.col("_is_spike").cum_sum().alias("_spike_group"))
    ])
    df = df.with_columns([
        (pl.int_range(1, pl.len() + 1).over("_spike_group")).alias("bars_since_spike")
    ])

    # 14. Lagged Momentum & Volatility Features (10 Lags)
    # capturing acceleration/deceleration and regime shifts
    for i in range(1, 11):
        df = df.with_columns([
            pl.col("cum_log_ret_reset").shift(i).alias(f"cum_log_ret_reset_lag{i}"),
            pl.col("dir_cum_sum_reset").shift(i).alias(f"dir_cum_sum_reset_lag{i}"),
            pl.col("rv_15m").shift(i).alias(f"rv_15m_lag{i}")
        ])
    
    # 14. Average Duration to 5 BPS and 3 BPS moves (Non-Leaking Features)
    close_arr = df['mid_close'].to_numpy()
    n = len(close_arr)
    durations_5 = np.full(n, 16.0)
    durations_3 = np.full(n, 12.0) # Default to 12 bars (3 hours) for 3bps
    
    t_5 = 5.0 / 10000.0
    t_3 = 3.0 / 10000.0
    
    for i in range(n - 16):
        entry_p = close_arr[i]
        found_5, found_3 = False, False
        for j in range(1, 16):
            diff = abs(close_arr[i+j] / entry_p - 1.0)
            if not found_3 and diff >= t_3:
                durations_3[i] = float(j)
                found_3 = True
            if not found_5 and diff >= t_5:
                durations_5[i] = float(j)
                found_5 = True
            if found_3 and found_5:
                break
    
    df = df.with_columns([
        pl.Series("_dur_5bps", durations_5),
        pl.Series("_dur_3bps", durations_3)
    ])
    
    df = df.with_columns([
        pl.col("_dur_5bps").shift(1).rolling_mean(window_size=100).fill_null(8.0).alias("avg_dur_5bps"),
        pl.col("_dur_3bps").shift(1).rolling_mean(window_size=100).fill_null(6.0).alias("avg_dur_3bps")
    ])
    
    # Clean up intermediate columns
    df = df.drop(["avg_gain", "avg_loss", "sma_50", "sma_200", "_sign", "_sign_group", "_dur_5bps", "_dur_3bps",
                  "_sum_abs_ret_2h", "_net_change_2h", "_upper_wick", "_lower_wick", "_range", "_tp", "_vwap_proxy",
                  "_gain_7", "_loss_7", "_sum_abs_ret_30m", "_net_change_30m", "_up_ticks", "_down_ticks", "_is_spike", "_spike_group"])
    
    return df


def main():
    """Process all pairs and save realistic OHLC data."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"Building Realistic OHLC Bars from Tick Data")
    print(f"Output: {OUTPUT_DIR}")
    print(f"Pairs: {len(PAIRS)}")
    print("-" * 50)
    
    for pair in PAIRS:
        print(f"\nProcessing {pair}...")
        
        # Build OHLC
        df = build_ohlc_for_pair(pair)
        
        if df is None or len(df) == 0:
            print(f"  Skipping {pair}: No data")
            continue
        
        # Compute features
        df = compute_features(df)
        
        # Add pair column
        df = df.with_columns(pl.lit(pair).alias("pair"))
        
        # Save
        output_path = os.path.join(OUTPUT_DIR, f"{pair}_ohlc.parquet")
        df.write_parquet(output_path)
        
        print(f"  Saved {len(df):,} bars to {output_path}")
        print(f"  Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    
    print("\n" + "=" * 50)
    print("Done!")


if __name__ == "__main__":
    main()
