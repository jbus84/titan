
import polars as pl
import pandas as pd
import os
import sys

# Add project root
sys.path.append(os.getcwd())

def eda_tick_data():
    print("=== TICK DATA EDA ===")
    
    # Path to one file
    f_path = "data/eurusd/EURUSD_202501_ticks.parquet"
    
    if not os.path.exists(f_path):
        print(f"Error: {f_path} not found. Check path.")
        return
        
    print(f"Loading {f_path}...")
    df = pl.read_parquet(f_path)
    
    print("\n[Columns]")
    print(df.columns)
    
    print("\n[Head]")
    print(df.head(5))
    
    print("\n[Stats]")
    # Check resolution / density
    start = df['timestamp'].min()
    end = df['timestamp'].max()
    dur_days = (end - start).total_seconds() / 86400
    count = len(df)
    
    print(f"Rows: {count:,}")
    print(f"Duration: {dur_days:.2f} days")
    print(f"Ticks/Day: {count/dur_days:,.0f}")
    
    # Check distinct values (Are is it Top of Book? Trades?)
    # If Bid/Ask cols exist
    if 'bid' in df.columns:
        spreads = (df['ask'] - df['bid']) * 10000 # pips usually? or price diff
        print(f"\nAvg Spread (Raw): {spreads.mean():.5f}")

if __name__ == "__main__":
    eda_tick_data()
