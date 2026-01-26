
import polars as pl
import os
import glob
import sys

# Add project root
sys.path.append(os.getcwd())

def eda_spread_analysis():
    print("=== SPREAD ANALYSIS (RETAIL vs ECN CHECK) ===")
    
    data_dir = "data/ml/features_ohlc_realistic"
    files = glob.glob(os.path.join(data_dir, "*.parquet"))
    
    if not files:
        print("No files found.")
        return
        
    for f in files:
        df = pl.read_parquet(f)
        pair = df['pair'][0] if 'pair' in df.columns else os.path.basename(f)
        
        # Calculate Spread from Bid/Ask columns if present, else use avg_spread
        # Spread in BPS = (Ask - Bid) / Mid * 10000
        
        if 'ask_close' in df.columns and 'bid_close' in df.columns:
            df = df.with_columns(
                ((pl.col('ask_close') - pl.col('bid_close')) / pl.col('mid_close') * 10000).alias('spread_bps_calc')
            )
            spread_col = 'spread_bps_calc'
        elif 'avg_spread' in df.columns:
            # avg_spread might be in pips or raw? Usually we normalize.
            # Let's check magnitude.
            spread_col = 'avg_spread'
        else:
            print(f"Skipping {pair} (No spread cols)")
            continue
            
        stats = df.select([
            pl.col(spread_col).mean().alias('mean'),
            pl.col(spread_col).median().alias('median'),
            pl.col(spread_col).quantile(0.95).alias('p95')
        ]).to_pandas()
        
        print(f"\n{pair}:")
        print(f"  Mean Spread:   {stats['mean'][0]:.2f} bps")
        print(f"  Median Spread: {stats['median'][0]:.2f} bps")
        print(f"  95% Spread:    {stats['p95'][0]:.2f} bps")

if __name__ == "__main__":
    eda_spread_analysis()
