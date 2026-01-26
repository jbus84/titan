
import polars as pl

def test_behavior():
    df = pl.DataFrame({
        "sign": [1, 1, 1, -1, -1, 1],
        "log_ret": [0.1, 0.2, 0.3, -0.1, -0.2, 0.1],
        "is_spike": [0, 1, 0, 0, 1, 0]
    })
    
    # Simulate the code in build_realistic_ohlc.py
    df = df.with_columns([
        (pl.col("sign") != pl.col("sign").shift(1)).fill_null(True).cum_sum().alias("_sign_group"),
        (pl.col("is_spike").cum_sum().alias("_spike_group"))
    ])
    
    # Current (Suspected Buggy) Implementation
    df = df.with_columns([
        (pl.col("log_ret").over("_sign_group").cum_sum() * 10).alias("cum_log_ret_reset_BUG"),
        (pl.lit(1.0).over("_sign_group").cum_sum()).alias("dir_cum_sum_reset_BUG"),
        (pl.lit(1).over("_spike_group").cum_sum()).alias("bars_since_spike_BUG")
    ])
    
    # Correct (Intended) Implementation - Corrected Syntax
    df = df.with_columns([
        (pl.col("log_ret").cum_sum().over("_sign_group") * 10).alias("cum_log_ret_reset_FIXED"),
        (pl.int_range(1, pl.len() + 1).over("_sign_group")).alias("dir_cum_sum_reset_FIXED"),
        (pl.int_range(1, pl.len() + 1).over("_spike_group")).alias("bars_since_spike_FIXED")
    ])
    
    print(df)

if __name__ == "__main__":
    test_behavior()
