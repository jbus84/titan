import polars as pl
import glob
import os
import numpy as np

def calculate_spreads():
    tick_dir = "/Users/danielfisher/repositories/forex-directional-forecasting/data/tick"
    pairs = [d for d in os.listdir(tick_dir) if os.path.isdir(os.path.join(tick_dir, d))]
    
    results = []
    print(f"| Pair | Median Spread (BPS) | 5th Pct | 95th Pct | Sample Size |")
    print(f"|---|---|---|---|---|")
    
    for p in sorted(pairs):
        files = glob.glob(os.path.join(tick_dir, p, "*ticks.parquet"))
        if not files:
            continue
            
        try:
            df = pl.read_parquet(files[0])
            if 'bid' in df.columns and 'ask' in df.columns:
                mid = (df['bid'] + df['ask']) / 2.0
                spread = (df['ask'] - df['bid']) / (mid + 1e-9) * 10000
                
                # Filter out extreme outliers for cleaner stats if necessary, but here we report raw
                median_spread = spread.median()
                p5 = np.percentile(spread, 5)
                p95 = np.percentile(spread, 95)
                count = len(df)
                
                print(f"| {p.upper()} | {median_spread:.2f} | {p5:.2f} | {p95:.2f} | {count:,} |")
                results.append({'pair': p.upper(), 'median': median_spread, 'p5': p5, 'p95': p95})
        except Exception as e:
            pass

if __name__ == "__main__":
    calculate_spreads()
