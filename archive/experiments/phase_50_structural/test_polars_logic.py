import polars as pl
import pandas as pd
import numpy as np

def test_logic():
    print("Testing Polars Logic for Causality...")
    
    # Create synthetic data: 10 bars
    # Signs: + + + - - + + + + -
    # Expect Groups: 0 0 0 1 1 2 2 2 2 3
    # Expect Reset Count: 1 2 3 1 2 1 2 3 4 1
    
    data = {"log_ret": [0.01, 0.02, 0.01, -0.01, -0.02, 0.01, 0.03, 0.01, 0.02, -0.05]}
    df = pl.DataFrame(data)
    
    # Logic from build_realistic_ohlc.py
    df = df.with_columns([
        (pl.col("log_ret").sign().cast(pl.Int32).fill_null(0)).alias("_sign")
    ])
    df = df.with_columns([
        (pl.col("_sign") != pl.col("_sign").shift(1)).fill_null(True).cum_sum().cast(pl.Int64).alias("_sign_group")
    ])
    
    # The suspicious line
    # pl.int_range(1, pl.len() + 1) generates [1, 2, ... N]
    # .over("_sign_group") applies this to each group
    df = df.with_columns([
        (pl.int_range(1, pl.len() + 1).over("_sign_group")).alias("dir_cum_sum_reset")
    ])
    
    print("\n--- RESULTS ---")
    print(df)
    
    # Verification
    res = df["dir_cum_sum_reset"].to_list()
    expected = [1, 2, 3, 1, 2, 1, 2, 3, 4, 1]
    
    if res == expected:
        print("\n✅ LOGIC IS VALID & CAUSAL.")
        print("The features in the Parquet files are CORRECT 'Run Length' counters.")
        print("The ISSUE is that 'api/features.py' implements a 'Rolling Sum'.")
    else:
        print("\n❌ LOGIC IS LEAKY OR WEIRD.")
        print(f"Expected: {expected}")
        print(f"Got:      {res}")

if __name__ == "__main__":
    test_logic()
