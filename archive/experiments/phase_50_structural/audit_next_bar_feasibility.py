
import polars as pl
import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime, timezone

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
    from src.strategy.news_filter import NewsFilter
except ImportError:
    print("Run from root")
    sys.exit(1)

def audit_next_bar_feasibility():
    print("=== NEXT-BAR (H=1) FEASIBILITY AUDIT (2025) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # 1. CALCULATE NEXT BAR RETURNS
    # Titan uses 15m bars usually.
    # We want: (Close_{t+1} / Close_t) - 1
    # Note: TitanTrainer loads features, but we need raw Close for this calculation if not present.
    # However, TitanTrainer usually returns a DF with OHLC if 'features_ohlc_realistic' is used.
    # Let's check columns. Usually 'close' is present or we can infer from returns.
    # Actually, we can use the 'log_ret' column if it exists and shift it back? 
    # 'log_ret' is usually ln(C_t / C_{t-1}). So shifting 'log_ret' by -1 gives next return.
    
    print("Preparing Data...")
    
    # Check if 'close' exists
    if 'close' in df.columns:
        df = df.with_columns(
            (pl.col('close').shift(-1) / pl.col('close') - 1).alias('next_ret')
        )
    else:
        # Fallback: log_ret is typically ret_1 or similar.
        # usually Titan has 'close' column.
        print("Error: 'close' column not found.")
        return

    # 2. DEFINE REGIMES
    df = df.with_columns([
        ((pl.col("avg_dur_5bps") < 3.3) & (pl.col("avg_dur_3bps") < 2.5)).alias("is_HighVelocity"),
        ((pl.col("avg_dur_5bps").is_between(3.3, 4.3)) & (pl.col("avg_dur_3bps").is_between(2.0, 2.5))).alias("is_MeanReversion"),
        ((pl.col("avg_dur_5bps").is_between(5.5, 7.0)) & (pl.col("avg_dur_3bps").is_between(3.0, 3.9))).alias("is_SlowDiffusion"),
        ((pl.col("avg_dur_5bps") > 7.0) | (pl.col("avg_dur_3bps") > 4.0)).alias("is_StickyChop"),
    ])
    
    # 3. FILTER FOR 2025
    start_dt = datetime(2025, 1, 1, tzinfo=timezone.utc)
    end_dt = datetime(2026, 1, 1, tzinfo=timezone.utc)
    
    audit_df = df.filter((pl.col('timestamp') >= start_dt) & (pl.col('timestamp') < end_dt))
    
    # News Filter
    nf = NewsFilter()
    audit_df = nf.apply_filter(audit_df)
    audit_df = audit_df.filter(pl.col('news_restricted') == False)
    
    # Drop rows where next_ret is null (last row)
    audit_df = audit_df.drop_nulls(subset=['next_ret'])
    
    # Calculate Yield Stats (BPS)
    audit_df = audit_df.with_columns(
        (pl.col('next_ret').abs() * 10000).alias('abs_yield_bps')
    )
    
    pdf = audit_df.to_pandas()
    print(f"Audit Rows: {len(pdf):,}")
    
    # 4. SEGMENT ANALYSIS
    segments = [
        ("EURGBP", "is_MeanReversion"),
        ("GBPUSD", "is_HighVelocity"),
        ("EURUSD", "is_HighVelocity"),
        ("USDJPY", "is_SlowDiffusion"),
        ("EURUSD", "is_MeanReversion"),
        ("USDCAD", "is_HighVelocity"), # Also checking the failed one
        ("USDCHF", "is_StickyChop"),   # Checking the dead one
    ]
    
    results = []
    
    spread_assumptions = {
        "EURUSD": 1.0,
        "GBPUSD": 1.2,
        "EURGBP": 1.5,
        "USDJPY": 1.1,
        "USDCAD": 1.3,
        "USDCHF": 1.5
    }
    
    for pair, regime in segments:
        subset = pdf[(pdf['pair'] == pair) & (pdf[regime] == True)]
        if len(subset) == 0: continue
        
        yields = subset['abs_yield_bps']
        spread = spread_assumptions.get(pair, 1.5)
        
        # Metrics
        mean_yield = yields.mean()
        median_yield = yields.median()
        p95_yield = yields.quantile(0.95)
        
        # Coverage
        # A trade needs > Spread to breakeven (slippage excluded for now)
        # Realistically needs > 2x Spread or Spread + 1bps to be viable?
        # Let's just measure % > Spread
        cover_1x = (yields > spread).mean()
        cover_2x = (yields > (spread * 2)).mean()
        cover_5bps = (yields > 5.0).mean()
        
        results.append({
            "Pair": pair,
            "Regime": regime.replace("is_", ""),
            "Count": len(subset),
            "Spread": spread,
            "Mean_Yield": mean_yield,
            "Median_Yield": median_yield,
            "Cover_1x": cover_1x,
            "Cover_2x": cover_2x,
            "Yield>5bps": cover_5bps
        })
        
    res_df = pd.DataFrame(results).sort_values("Mean_Yield", ascending=False)
    
    print("\n=== H=1 (NEXT BAR) PHYSICS AUDIT ===")
    print(res_df.to_string(index=False, float_format="%.2f"))
    
    print("\nAnalysis:")
    for _, row in res_df.iterrows():
        viability = "LOW"
        if row['Mean_Yield'] > (row['Spread'] * 3): viability = "HIGH"
        elif row['Mean_Yield'] > (row['Spread'] * 2): viability = "MEDIUM"
        
        print(f"- {row['Pair']} ({row['Regime']}): Avg Yield {row['Mean_Yield']:.1f}bps vs Spread {row['Spread']}bps. Viability: {viability}")

if __name__ == "__main__":
    audit_next_bar_feasibility()
