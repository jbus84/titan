
import polars as pl
import numpy as np

def inspect_data():
    df = pl.read_parquet("data/metal_clique.parquet")
    print(f"Total Rows: {len(df)}")
    
    metals = ["gold", "silver", "copper"]
    
    # Re-calculate features to see what's going into the model
    for m in metals:
        df = df.with_columns(
            (pl.col(f"{m}_close").log().diff()).alias(f"{m}_ret")
        )
    
    for m in metals:
        df = df.with_columns(
            pl.col(f"{m}_ret").rolling_std(60).alias(f"{m}_vol")
        )
        
    df = df.drop_nulls()
    print(f"Rows after drop_nulls: {len(df)}")
    
    # Check stats for features
    features = []
    for m in metals:
        features.extend([f"{m}_ret", f"{m}_vol", f"{m}_close"])
        
    print("\nFeature Statistics:")
    for feat in features:
        min_val = df[feat].min()
        max_val = df[feat].max()
        mean_val = df[feat].mean()
        nan_count = df[feat].is_nan().sum()
        inf_count = df[feat].is_infinite().sum()
        zeros_count = (df[feat] == 0).sum()
        
        print(f"{feat}: Min={min_val:.6f}, Max={max_val:.6f}, Mean={mean_val:.6f}, NaNs={nan_count}, Infs={inf_count}, Zeros={zeros_count}")

if __name__ == "__main__":
    inspect_data()
