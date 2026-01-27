
import polars as pl
import glob
import os

def analyze_spreads():
    print("=== TITAN SPREAD TREND ANALYSIS (2018-2025) ===")
    
    files = glob.glob("data/ml/features_ohlc_realistic/*.parquet")
    if not files:
        print("No files found.")
        return
        
    print(f"Loading {len(files)} pairs...")
    
    # Load and concatenate
    dfs = []
    for f in files:
        pair = os.path.basename(f).split('_')[0]
        try:
            df = pl.scan_parquet(f)
            # Calculate spread in BPS if not present, or use bid/ask
            # We have bid_close and ask_close
            df = df.with_columns([
                pl.lit(pair).alias('pair'),
                (pl.col('timestamp').dt.year()).alias('year'),
                ((pl.col('ask_close') - pl.col('bid_close')) / pl.col('bid_close') * 10000).alias('spread_bps')
            ])
            dfs.append(df)
        except Exception as e:
            print(f"Skipping {f}: {e}")
            
    if not dfs:
        return

    all_data = pl.concat(dfs)
    
    # 1. Group by Year (Global)
    print("\n--- GLOBAL AVERAGE SPREAD BY YEAR ---")
    stats = all_data.group_by("year").agg([
        pl.col("spread_bps").mean().alias("avg_spread"),
        pl.col("spread_bps").median().alias("median_spread"),
        pl.count().alias("count")
    ]).sort("year").collect()
    
    print(stats)
    
    # 2. Group by Pair and OOS (2024-2025)
    print("\n--- 2025 SPREAD BY PAIR ---")
    pair_stats = all_data.filter(pl.col("year") == 2025).group_by("pair").agg([
        pl.col("spread_bps").mean().alias("avg_spread_2025"),
        pl.col("spread_bps").min().alias("min_spread")
    ]).sort("avg_spread_2025").collect()
    
    print(pair_stats)

if __name__ == "__main__":
    analyze_spreads()
