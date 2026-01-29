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
PAIRS = [
    "EURUSD", "GBPUSD", "USDJPY", "USDCAD", "AUDUSD", "NZDUSD", "USDCHF", 
    "EURGBP", "EURJPY", "GBPJPY", "EURCHF", "GBPCAD", "AUDCAD", "NZDCAD", "AUDNZD",
    "XAUUSD", "XAGUSD", "XBRUSD"
]
BAR_INTERVAL = "1m"
IRS_INDEX_MODE = "lsq"
IRS_LOO_SCOPE = "usd_only"
IRS_MIN_GAP_BPS = 25.0
IRS_MAX_FFILL_BARS = 4


def build_ohlc_for_pair(pair: str) -> pl.DataFrame:
    """Build realistic OHLC from tick data for a single pair."""
    # Handle HistData Aliases
    search_pair = pair
    if pair == 'XBRUSD': search_pair = 'BCOUSD'
    
    tick_files = sorted(glob.glob(os.path.join(TICK_ROOT, search_pair, f"{search_pair}_*_ticks.parquet")))
    
    # If no files found in external root, check local data/tick (Where we keep XBRUSD)
    if not tick_files:
        local_tick_root = "data/tick"
        tick_files = sorted(glob.glob(os.path.join(local_tick_root, search_pair, f"{search_pair}_*_ticks.parquet")))
    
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
    # Volatility features (Windows scaled x15 for 1m data)
    # 1h = 60 bars, 4h = 240 bars, 24h = 1440 bars
    df = df.with_columns([
        (pl.col("ret_1").rolling_std(window_size=60) * 10000).alias("vol_1h"),
        (pl.col("ret_1").rolling_std(window_size=240) * 10000).alias("vol_4h"),
        (pl.col("ret_1").rolling_std(window_size=1440) * 10000).alias("vol_24h"),
    ])
    
    # Momentum
    df = df.with_columns([
        pl.col("mid_close").pct_change(n=60).alias("roc_1h"),
        pl.col("mid_close").pct_change(n=240).alias("roc_4h"),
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
    # A. Volatility Slope (1h) - shift(60)
    df = df.with_columns([
        ((pl.col("rv_15m") - pl.col("rv_15m").shift(60)) / (pl.col("rv_15m").shift(60) + 1e-6)).alias("vol_slope_1h")
    ])

    # B. Range Compression (Current Range vs Median Range) - 48*15 = 720
    df = df.with_columns([
        (pl.col("range_1h") / (pl.col("range_1h").rolling_median(window_size=720).fill_null(strategy="forward") + 1e-9)).alias("range_compression_ratio")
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
    # Spike = current rv_15m > 2.5x mean (96*15 = 1440)
    df = df.with_columns([
        (pl.col("rv_15m") > (pl.col("rv_15m").rolling_mean(1440) * 2.5)).cast(pl.Int32).alias("_is_spike")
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


def compute_macro_features(df_15m: pl.DataFrame) -> pl.DataFrame:
    """
    Compute Daily and Weekly macro features from 15m data.
    Uses proper resampling and causal joining (join_asof backward).
    """
    # 1. Resample to Daily (1D)
    # We use the LAST close of the day, etc.
    df_daily = df_15m.group_by_dynamic(
        "timestamp", 
        every="1d", 
        closed="left", 
        label="left"
    ).agg([
        pl.col("open").first().alias("open_1d"),
        pl.col("high").max().alias("high_1d"),
        pl.col("low").min().alias("low_1d"),
        pl.col("mid_close").last().alias("close_1d"),
        pl.col("tick_count").sum().alias("vol_1d_raw")
    ])
    
    # Check for sufficient data
    if len(df_daily) < 20: 
        return df_15m
        
    # 2. Compute Daily Features (RSI, ATR, Trend)
    
    # RSI-14 (Daily)
    delta = df_daily["close_1d"].diff()
    gain = pl.when(delta > 0).then(delta).otherwise(0)
    loss = pl.when(delta < 0).then(-delta).otherwise(0)
    
    avg_gain = gain.rolling_mean(window_size=14)
    avg_loss = loss.rolling_mean(window_size=14)
    
    rsi_1d = 100 - 100 / (1 + avg_gain / (avg_loss + 1e-10))
    
    # ATR-14 (Daily)
    tr = pl.max_horizontal([
        df_daily["high_1d"] - df_daily["low_1d"],
        (df_daily["high_1d"] - df_daily["close_1d"].shift(1)).abs(),
        (df_daily["low_1d"] - df_daily["close_1d"].shift(1)).abs()
    ])
    atr_1d = tr.rolling_mean(window_size=14)
    
    # ADX-14 (Daily)
    # 1. Directional Movement (+DM, -DM)
    high_diff = df_daily["high_1d"].diff()
    low_diff = -df_daily["low_1d"].diff()
    
    p_dm = pl.when((high_diff > low_diff) & (high_diff > 0)).then(high_diff).otherwise(0.0)
    m_dm = pl.when((low_diff > high_diff) & (low_diff > 0)).then(low_diff).otherwise(0.0)
    
    # 2. Smoothed DM and TR (Wilder's Smoothing approx with rolling mean)
    p_dm_smooth = p_dm.rolling_mean(window_size=14)
    m_dm_smooth = m_dm.rolling_mean(window_size=14)
    atr_smooth = tr.rolling_mean(window_size=14)
    
    # 3. +DI and -DI
    p_di = 100 * (p_dm_smooth / (atr_smooth + 1e-10))
    m_di = 100 * (m_dm_smooth / (atr_smooth + 1e-10))
    
    # 4. DX and ADX
    dx = 100 * ((p_di - m_di).abs() / (p_di + m_di + 1e-10))
    adx_1d = dx.rolling_mean(window_size=14)
    
    # Daily Trend (SMA 50 Daily)
    sma_50_1d = df_daily["close_1d"].rolling_mean(window_size=50)
    dist_sma50_1d = (df_daily["close_1d"] - sma_50_1d) / sma_50_1d
    
    # Weekly Pivot (5-Day Rolling Mean approx)
    pivot_weekly = df_daily["close_1d"].rolling_mean(window_size=5)
    dist_weekly = (df_daily["close_1d"] - pivot_weekly) / pivot_weekly

    # Phase 78: Smart Features Restoration
    
    # 1. Volume Ratio (vs 30-day Avg)
    vol_ma_30 = df_daily["vol_1d_raw"].rolling_mean(window_size=30)
    vol_ratio_1d = df_daily["vol_1d_raw"] / (vol_ma_30 + 1.0)
    
    # 2. Efficiency Ratio (Displacement / Range)
    # High Efficiency = Strong Trend. Low Efficiency = Chop/Whipsaw.
    range_1d = (df_daily["high_1d"] - df_daily["low_1d"])
    disp_1d = (df_daily["close_1d"] - df_daily["open_1d"]).abs()
    efficiency_1d = disp_1d / (range_1d + 1e-9)
    
    # 3. Wick Skew (Rejection imbalance)
    # Upper Wick = High - Max(Open, Close)
    # Lower Wick = Min(Open, Close) - Low
    # Skew = Upper - Lower. Positive = Bearish Rejection. Negative = Bullish Rejection.
    # Normalize by Range to make it unitless.
    open_close_max = pl.max_horizontal(["open_1d", "close_1d"])
    open_close_min = pl.min_horizontal(["open_1d", "close_1d"])
    upper_wick = df_daily["high_1d"] - open_close_max
    lower_wick = open_close_min - df_daily["low_1d"]
    wick_skew_1d = (upper_wick - lower_wick) / (range_1d + 1e-9)
    
    # 4. Close Position (0..1)
    close_pos_1d = (df_daily["close_1d"] - df_daily["low_1d"]) / (range_1d + 1e-9)
    
    # Assemble Daily Features
    df_daily = df_daily.with_columns([
        rsi_1d.alias("rsi_1d"),
        atr_1d.alias("atr_1d"),
        dist_sma50_1d.alias("dist_sma50_1d"),
        dist_weekly.alias("dist_weekly_1d"),
        vol_ratio_1d.alias("vol_ratio_1d"),
        efficiency_1d.alias("efficiency_1d"),
        wick_skew_1d.alias("wick_skew_1d"),
        close_pos_1d.alias("close_pos_1d"),
        adx_1d.alias("adx_1d")
    ])
    
    # 3. Join back to 15m (Causal)
    df_daily = df_daily.with_columns([
        (pl.col("timestamp") + pl.duration(days=1)).dt.cast_time_unit("ns").dt.replace_time_zone("UTC")
    ])
    
    df_macro = df_daily.select([
        "timestamp", 
        "rsi_1d", "atr_1d", "dist_sma50_1d", "dist_weekly_1d",
        "vol_ratio_1d", "efficiency_1d", "wick_skew_1d", "close_pos_1d", "adx_1d"
    ])
    
    # Ensure left side is also sorted (it should be) and aligned timezones
    # The left side comes from Parquet which is usually ns.
    
    # Join
    df_joined = df_15m.join_asof(df_macro, on="timestamp", strategy="backward")
    
    # 4. Fill Nulls (Initial period)
    df_joined = df_joined.with_columns([
        pl.col("rsi_1d").fill_null(50.0),
        pl.col("atr_1d").fill_null(0.0),
        pl.col("dist_sma50_1d").fill_null(0.0),
        pl.col("dist_weekly_1d").fill_null(0.0),
        pl.col("vol_ratio_1d").fill_null(1.0),
        pl.col("efficiency_1d").fill_null(0.5),
        pl.col("wick_skew_1d").fill_null(0.0),
        pl.col("close_pos_1d").fill_null(0.5),
        pl.col("adx_1d").fill_null(20.0)
    ])
    
    return df_joined


def main():
    """Process all pairs and save realistic OHLC data."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"Building Realistic OHLC Bars from Tick Data")
    print(f"Output: {OUTPUT_DIR}")
    print(f"Pairs: {len(PAIRS)}")
    print("-" * 50)
    

    # Collection for Panel Processing
    # pair_dfs = {}  # REMOVED to avoid OOM
    
    for pair in PAIRS:
        print(f"\nProcessing {pair}...")
        
        # Build OHLC
        df = build_ohlc_for_pair(pair)
        
        if df is None or len(df) == 0:
            print(f"  Skipping {pair}: No data")
            continue
        
        
        # Compute features
        # df = compute_features(df)
        
        # Compute Macro Features (Phase 76)
        # df = compute_macro_features(df)
        
        # Add pair column
        df = df.with_columns(pl.lit(pair).alias("pair"))
        
        # SAVE IMMEDIATELY (Avoid OOM)
        output_path = os.path.join(OUTPUT_DIR, f"{pair}_ohlc.parquet")
        df.write_parquet(output_path)
        print(f"  Saved {len(df):,} bars to {output_path}")
        
        # Force cleanup
        del df
        import gc
        gc.collect()

    # --- PHASE 89: IRS PANEL INTEGRATION (SKIPPED FOR 1M BUILD) ---
    # Running IRS LSQ on 1-minute data across 20 years is extremely heavy (10M+ rows).
    # Since we are building component data for resampling, we skip the immediate panel step.
    print("\nSkipping IRS Global Signals (Panel Mode) for 1m Resolution.")
    # Downstream processes should resample to 15m before running IRS logic.
    
    # print("\nComputing IRS Global Signals (Panel Mode)...")
    # try: 
    #   ... (SKIP) ... 
    
    pass 

    """
    try:
        from src.strategy.irs_generator import IRSGenerator
        import pandas as pd
        
        # 1. Pivot Prices for IRS Generator
        # We need a pandas DataFrame with DatetimeIndex and columns=Pair
        # We extract 'mid_close' (or 'close') from the Polars DFs
        
        price_series = []
        for pair, df in pair_dfs.items():
            # Extract timestamp and close
            p_df = df.select(["timestamp", "mid_close"]).to_pandas().set_index("timestamp")
            p_df.columns = [pair] # Rename col to pair name
            price_series.append(p_df)
            
        if price_series:
            prices_df = pd.concat(price_series, axis=1).sort_index()
            if IRS_MAX_FFILL_BARS is not None:
                prices_df = prices_df.ffill(limit=IRS_MAX_FFILL_BARS)
            else:
                prices_df = prices_df.ffill()
            
            # 2. Generate Signals
            gen = IRSGenerator(
                z_window_days=20,
                timeframe_hours=0.25, # Note: IRS Generator still set to 15m (0.25) logic - might need adjustment or resampling?
                # Actually, if we pass 1m data to IRSGenerator, it might treat it as 1m bars. 
                # This could be slow. But requested is just "build 1m data".
                # For now let's skip IRS panel integration for 1m or accept it runs on 1m.
                # User said "Assume we will be able to resample this up".
                # So we probably shouldn't run IRS gen here on 1m if it's slow.
                index_mode=IRS_INDEX_MODE,
                loo_scope=IRS_LOO_SCOPE,
                min_gap_bps=IRS_MIN_GAP_BPS,
            )
            # Override targets to include ALL processed pairs if possible
            # But IRSGenerator usually has a fixed target list. 
            # We should ensure it computes Z-scores for available pairs in pair_map.
            
            # Note: generate_signals returns columns like '{pair}_Z'
            signals = gen.generate_signals(prices_df)
            
            # 3. Inject back into Pair DFs
            for pair in pair_dfs.keys():
                pair_cols = [c for c in signals.columns if c.startswith(f"{pair}_")]
                
                if pair_cols:
                    print(f"  Injecting IRS Features for {pair}: {pair_cols}")
                    
                    # Extract Series
                    sig_subset = signals[pair_cols].copy()
                    sig_subset.index.name = "timestamp"
                    sig_subset = sig_subset.reset_index()
                    
                    # Convert to Polars
                    sig_pl = pl.from_pandas(sig_subset)
                    
                    # Ensure timezone consistency (Strip TZ to match pair_dfs which are likely UTC-aware->Parquet)
                    # pair_dfs usually have ns timestamps. signals index likely ns.
                    # We will join on timestamp.
                    
                    # Join
                    pair_dfs[pair] = pair_dfs[pair].join(sig_pl, on="timestamp", how="left")
                    
                else:
                    print(f"  Warning: No IRS signal generated for {pair} (Not in target list?)")
                    
    except ImportError:
        print("  Error: Could not import IRSGenerator. Integration skipped.")
    except Exception as e:
        print(f"  Error during IRS Integration: {e}")
    """

    # --- SAVE ---
    # print("\nSaving Feature Sets...")
    # for pair, df in pair_dfs.items():
    #     output_path = os.path.join(OUTPUT_DIR, f"{pair}_ohlc.parquet")
    #     df.write_parquet(output_path)
    #     print(f"  Saved {len(df):,} bars to {output_path}")

    print("\n" + "=" * 50)
    print("Done!")


if __name__ == "__main__":
    main()
