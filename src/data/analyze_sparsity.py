
import polars as pl

def analyze_sparsity():
    print("Loading Parquet...")
    df = pl.read_parquet("data/metal_clique.parquet")
    
    # Add hour column
    df = df.with_columns(pl.col("timestamp").dt.hour().alias("hour"))
    
    metals = ["gold", "silver", "copper"]
    
    print("\n--- Individual Metal Counts by Hour ---")
    for m in metals:
        # Count > 0 per hour
        valid = df.filter(pl.col(f"{m}_close") > 0)
        print(f"\n{m.upper()} Valid Rows: {len(valid)}")
        hourly_counts = valid.group_by("hour").count().sort("hour")
        print(hourly_counts)

    print("\n--- Intersection vs Union ---")
    # Rows where at least one is valid
    union_valid = df.filter(
        (pl.col("gold_close") > 0) | 
        (pl.col("silver_close") > 0) | 
        (pl.col("copper_close") > 0)
    )
    print(f"Union (At least 1 valid): {len(union_valid)}")
    
    # Rows where ALL are valid
    intersection = df.filter(
        (pl.col("gold_close") > 0) & 
        (pl.col("silver_close") > 0) & 
        (pl.col("copper_close") > 0)
    )
    print(f"Intersection (All 3 valid): {len(intersection)}")
    
    # Rows where Gold is valid but Copper is NOT
    gold_no_copper = df.filter(
        (pl.col("gold_close") > 0) & 
        (pl.col("copper_close") <= 0)
    )
    print(f"\nGold Valid / Copper Invalid: {len(gold_no_copper)}")
    if len(gold_no_copper) > 0:
        print("Hourly distribution of Missing Copper:")
        print(gold_no_copper.group_by("hour").count().sort("hour"))

if __name__ == "__main__":
    analyze_sparsity()
