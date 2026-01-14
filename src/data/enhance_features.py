import polars as pl
import numpy as np
from pathlib import Path

def compute_enhanced_features(df):
    """
    Adds Basis, FX Impulse, Buying Pressure, and Volatility Regime features.
    """
    print("Computing enhanced features...")
    
    # 1. Basis (Log Spread between Futures and Spot)
    # Ensure columns exist. We likely aligned them in `create_graph_dataset.py`.
    # But wait, create_graph_dataset just saved the node features or the full dataframe?
    # It computed on the fly. We should re-load the raw aligned data or the intermediate.
    
    # Better to robustly re-calculate or verify columns.
    # Assuming 'gc_close' and 'xau_close' exist based on previous script.
    
    df = df.with_columns(
        (pl.col('gc_close') / pl.col('xau_close')).log().alias('basis_log')
    )
    
    # 2. FX Impulse (EUR strength vs JPY strength)
    # Divergence: If EUR is up and JPY is down (USDJPY up), USD is King?
    # EURUSD up = USD Weak. USDJPY up = USD Strong.
    # If EURUSD UP (USD Weak) AND USDJPY DOWN (USD Weak) -> USD Collapse -> Gold Fly?
    # Impulse = EUR_Ret - JPY_Ret (roughly). Better: EUR_Ret + (JPY_Ret * -1)?
    # USDJPY correlates inversely with Gold usually.
    # Let's just give raw returns and let model figure out diffs.
    # But explicit diff helps trees.
    
    df = df.with_columns(
        (pl.col('eur_close').pct_change().fill_null(0) - pl.col('jpy_close').pct_change().fill_null(0)).alias('fx_impulse')
    )
    
    # 3. Buying Pressure (Intra-bar)
    # (Close - Open) / (High - Low). Avoid div/0.
    def calc_pressure(prefix):
        return (
            (pl.col(f'{prefix}_close') - pl.col(f'{prefix}_open')) / 
            (pl.col(f'{prefix}_high') - pl.col(f'{prefix}_low') + 1e-6)
        ).alias(f'{prefix}_pressure')

    df = df.with_columns([
        calc_pressure('gc'),
        calc_pressure('xau')
    ])
    
    # 4. Volatility Regime to exclude noise
    # We already have 'vol_60m'.
    
    return df

def generate_binary_labels(df, horizon=10):
    """
    Generates binary labels (1=Up, 0=Down) but marks 'Neutral' samples to be dropped.
    Neutral: |Return| < 0.5 * Volatility
    """
    print("Generating High-Confidence Binary Labels...")
    
    # Forward Return (10m)
    # Logic: VWAP of t+1 to t+10
    indexer = pl.col('xau_close').shift(-1)
    df = df.with_columns(
        pl.col('xau_close')
        .rolling_mean(window_size=horizon)
        .shift(-horizon)
        .alias('fwd_mean_10m')
    )
    
    df = df.with_columns(
        ((pl.col('fwd_mean_10m') / pl.col('xau_close')) - 1).alias('fwd_ret_10m')
    )
    
    # Threshold
    # User said: "Add no-trade class".
    # Strategy: We label samples as:
    # 1: Significant Up
    # 0: Significant Down
    # -1: Noise (Ignore in training)
    
    threshold = pl.col('vol_60m') * 0.5 # Higher threshold for 'Significant'
    min_move = 0.00015 # 1.5 bps min
    
    df = df.with_columns(
        (threshold.clip(lower_bound=min_move)).alias('strict_threshold')
    )
    
    df = df.with_columns(
        pl.when(pl.col('fwd_ret_10m') > pl.col('strict_threshold')).then(1)
        .when(pl.col('fwd_ret_10m') < -pl.col('strict_threshold')).then(0) # Down
        .otherwise(-1) # Noise
        .alias('binary_label')
    )
    
    return df

def main():
    # Load standardized 1-min aligned data
    # We might need to recreate it if 'graph_dataset_10min.parquet' doesn't have raw columns
    # Let's assume we use the inputs: `data/eurusd_2025.parquet`, `data/gold...`
    # Or just reuse the logic from `create_graph_dataset.py` by importing?
    # Safer to copy alignment logic to ensure we have all raw columns like Open/High/Low for Pressure.
    
    # REPEAT ALIGNMENT (Fast)
    print("Loading Raw Data...")
    eur = pl.read_parquet('data/eurusd_2025.parquet') # Ticks? No, we need 1-min resampled.
    # We saved resampled data? No, we computed in memory.
    # Let's assume `create_graph_dataset.py` saved a file? No, it saved `graph_dataset_10min.parquet`.
    # Does that file have raw columns?
    try:
        df_existing = pl.read_parquet('data/graph_dataset_10min.parquet')
        if 'gc_open' in df_existing.columns:
            print("Found raw columns in existing dataset.")
            df = df_existing
        else:
            raise ValueError("Raw columns missing")
    except:
        print("Regenerating alignment...")
        # (Simplified alignment, assuming previous script ran or we call similar logic)
        # Actually, let's just run `create_graph_dataset.py` but modify it to save raw features?
        # Better: Import the functions.
        from src.data.create_graph_dataset import load_and_prep_gold_data, resample_ticks_to_1min
        
        eur_1m = resample_ticks_to_1min('data/eurusd_2025.parquet', 'eur')
        jpy_1m = resample_ticks_to_1min('data/usdjpy_2025.parquet', 'jpy')
        futures, spot = load_and_prep_gold_data()
        
        df = futures.join(spot, on='timestamp', how='full', coalesce=True)
        df = df.join(eur_1m, on='timestamp', how='left')
        df = df.join(jpy_1m, on='timestamp', how='left')
        df = df.sort('timestamp').with_columns(pl.all().forward_fill()).drop_nulls(subset=['xau_close'])
        
        # Add basic vol needed for next steps
        df = df.with_columns(
             pl.col('xau_close').pct_change().rolling_std(window_size=60).fill_null(0).alias('vol_60m')
        )

    # Enhance
    df = compute_enhanced_features(df)
    df = generate_binary_labels(df)
    
    # Filter for Training
    # We will save the FULL dataset, but add a column `train_mask` = (binary_label != -1)
    df = df.with_columns(
        (pl.col('binary_label') != -1).alias('train_mask')
    )
    
    print("\nLabel Distribution (High Confidence Only):")
    print(df.filter(pl.col('train_mask'))['binary_label'].value_counts())
    
    out_file = 'data/enhanced_dataset.parquet'
    print(f"Saving to {out_file}...")
    df.write_parquet(out_file)

if __name__ == "__main__":
    main()
