
import polars as pl
import pandas as pd

# Load Data
try:
    df_regime = pl.read_parquet("eda/aligned_data_regimes.parquet")
    df_spread = pl.read_parquet("eda/spot_spread_1m.parquet")
except Exception as e:
    print(f"Error loading data: {e}")
    exit(1)

print(f"Regime Data: {df_regime.shape}")
print(f"Spread Data: {df_spread.shape}")

# Join on Timestamp
# Ensure timezone awareness matches or strip it. 
# Polars handles join well if types match.
df = df_regime.join(df_spread, on="timestamp", how="inner")

print(f"Joined Data: {df.shape}")

# Analyze Spread by Regime
stats = df.group_by("is_regime_b").agg([
    pl.col("spread_mean").mean().alias("avg_spread"),
    pl.col("spread_max").mean().alias("avg_max_spread"),
    pl.col("spread_std").mean().alias("avg_spread_vol"),
    pl.col("tick_count").mean().alias("avg_liquidity")
])

# Format for Display
summary_data = []
for row in stats.iter_rows(named=True):
    regime = "Regime B (Dislocation)" if row["is_regime_b"] else "Regime A (Normal)"
    summary_data.append({
        "Regime": regime,
        "Avg Spread ($)": row["avg_spread"],
        "Avg Max Spread ($)": row["avg_max_spread"],
        "Liquidity (Ticks/min)": row["avg_liquidity"]
    })

df_res = pd.DataFrame(summary_data).sort_values("Regime", ascending=False) # A first
print("\n--- Spot Execution Cost Analysis ---")
print(df_res.to_markdown(index=False, floatfmt=".4f"))

# Calculate Ratio
# Determine multiplier (Regime B / Regime A)
vals_a = df_res[df_res["Regime"] == "Regime A (Normal)"].iloc[0]
vals_b = df_res[df_res["Regime"] == "Regime B (Dislocation)"].iloc[0]

spread_ratio = vals_b["Avg Spread ($)"] / vals_a["Avg Spread ($)"]
print(f"\nSpread Multiplier (Dislocation / Normal): {spread_ratio:.2f}x")

if spread_ratio > 2.0:
    print("WARNING: Execution costs DOUBLE during dislocation.")
else:
    print("Execution costs are relatively stable compared to basis expansion.")
