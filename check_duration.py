
import polars as pl
import os

DATA_PATH = "eda/aligned_data.parquet"
if not os.path.exists(DATA_PATH):
    DATA_PATH = "aligned_data.parquet"

if os.path.exists(DATA_PATH):
    df = pl.read_parquet(DATA_PATH)
    start = df["timestamp"].min()
    end = df["timestamp"].max()
    duration = end - start
    print(f"Start: {start}")
    print(f"End:   {end}")
    print(f"Duration: {duration}")
    print(f"Total Rows: {len(df)}")
else:
    print("Data file not found.")
