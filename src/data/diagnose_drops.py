
import polars as pl
import numpy as np

def diagnose():
    print("Loading Parquet...")
    df = pl.read_parquet("data/metal_clique.parquet")
    total_len = len(df)
    print(f"Total Raw Rows: {total_len}")
    
    metals = ["gold", "silver", "copper"]
    
    # Check Price Validity
    for m in metals:
        valid_count = df.filter(pl.col(f"{m}_close") > 0).height
        print(f"Valid {m} prices (>0): {valid_count} ({valid_count/total_len*100:.1f}%)")
        
    # Check Intersection (All > 0)
    valid_intersection = df.filter(
        (pl.col("gold_close") > 0) & 
        (pl.col("silver_close") > 0) & 
        (pl.col("copper_close") > 0)
    ).height
    print(f"Intersection (All Metals > 0): {valid_intersection} ({valid_intersection/total_len*100:.1f}%)")
    
    # Check NaN creation from Volatility/Returns
    # Filter to intersection first
    df = df.filter(
        (pl.col("gold_close") > 0) & 
        (pl.col("silver_close") > 0) & 
        (pl.col("copper_close") > 0)
    )
    
    # Calc features to see if NaNs are created
    for m in metals:
        df = df.with_columns(
            (pl.col(f"{m}_close").log().diff()).alias(f"{m}_ret")
        )
    for m in metals:
        df = df.with_columns(
            pl.col(f"{m}_ret").rolling_std(60).alias(f"{m}_vol")
        )

    clean_len = df.drop_nulls().height
    print(f"Rows after Feature Eng + Drop Nulls: {clean_len}")
    print(f"Loss from Feature Calculation (NaNs?): {valid_intersection - clean_len}")
    
    # Where are the NaNs coming from?
    if valid_intersection - clean_len > 1000:
        print("\nChecking for Specific NaN columns:")
        for col in df.columns:
            nulls = df[col].null_count()
            if nulls > 0:
                print(f"  {col}: {nulls} nulls")

if __name__ == "__main__":
    diagnose()
