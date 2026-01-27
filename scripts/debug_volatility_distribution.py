
import polars as pl
import glob
import numpy as np

def analyze_volatility():
    print("=== TITAN VOLATILITY DISTRIBUTION ANALYSIS (2024-2025) ===")
    
    # Load Real OHLC Data
    files = glob.glob("data/ml/features_ohlc_realistic/*.parquet")
    if not files:
        print("No feature files found.")
        return
        
    print(f"Loading data from {len(files)} files...")
    # Add 'vol_1h' to selection
    df = pl.scan_parquet(files).select(['pair', 'timestamp', 'close', 'bid_close', 'ask_close', 'vol_1h']).collect()
    
    # Filter for OOS (late 2024 or 2025)
    df = df.filter(pl.col('timestamp') >= pl.lit("2024-01-01 00:00:00").str.to_datetime().dt.replace_time_zone("UTC"))
    
    # Calculate N=5 (1.25h) Moves
    dfs = []
    for pair in df['pair'].unique().to_list():
        sub = df.filter(pl.col('pair') == pair).sort('timestamp')
        
        # Calculate Forward Move
        sub = sub.with_columns([
            (pl.col('close').shift(-5).alias('close_future')),
            (pl.col('ask_close') - pl.col('bid_close')).alias('spread_raw')
        ])
        
        sub = sub.drop_nulls()
        
        sub = sub.with_columns([
            ( (pl.col('close_future') - pl.col('close')).abs() / pl.col('close') * 10000 ).alias('move_bps'),
            ( pl.col('spread_raw') / pl.col('close') * 10000 ).alias('spread_bps')
        ])
        
        dfs.append(sub.select(['pair', 'timestamp', 'move_bps', 'spread_bps', 'vol_1h']))
        
    results = pl.concat(dfs)
    
    print(f"\nTotal Intervals Analyzed: {len(results):,}")
    
    # Global Stats
    trap_rate_glob = (results['move_bps'] < (results['spread_bps'] + 0.5)).mean()
    print(f"Global Trap Rate: {trap_rate_glob:.1%}")
    
    # Conditional Analysis (Vol_1H Gate)
    print("\n--- VOLATILITY GATING (Trap Avoidance) ---")
    gate_thresholds = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0]
    
    for g in gate_thresholds:
        subset = results.filter(pl.col('vol_1h') > g)
        if len(subset) == 0: continue
        
        trap_pct = (subset['move_bps'] < (subset['spread_bps'] + 0.5)).mean()
        avg_move = subset['move_bps'].mean()
        coverage = len(subset) / len(results)
        
        print(f"Vol_1h > {g:.1f}: Trap Rate = {trap_pct:.1%} | Avg Move = {avg_move:.2f} BPS | Coverage = {coverage:.1%}")

    # Spread Trap Frequency (Move < Spread)
    trap_count = (results['move_bps'] < results['spread_bps']).sum()
    trap_pct = trap_count / len(results)
    print(f"\n> RAW SPREAD TRAP (Move < LiveSpread): {trap_pct:.1%}")
    
    # Commission adjusted Trap? (Spread + 0.5)
    trap_comm_count = (results['move_bps'] < (results['spread_bps'] + 0.5)).sum()
    trap_comm_pct = trap_comm_count / len(results)
    print(f"> REAL TRAP (Move < LiveSpread + 0.5 Comm): {trap_comm_pct:.1%}")

if __name__ == "__main__":
    analyze_volatility()
