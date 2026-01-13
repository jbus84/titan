
import databento as db
import pandas as pd
import os

def inspect_dbn():
    data_dir = "data"
    files = ["gold.dbn.zst", "silver.dbn.zst", "copper.dbn.zst"]
    
    for filename in files:
        path = os.path.join(data_dir, filename)
        if not os.path.exists(path):
            continue
            
        print(f"\nScanning {filename}...")
        stored_data = db.DBNStore.from_file(path)
        df = stored_data.to_df()
        
        print(f"Columns: {df.columns.tolist()}")
        if 'symbol' in df.columns:
            unique_symbols = df['symbol'].unique()
            print(f"Unique Symbols ({len(unique_symbols)}): {unique_symbols[:10]}")
            
            # Check overlap logic
            # Group by timestamp and count unique symbols
            counts = df.groupby('ts_event')['symbol'].nunique()
            max_concurrent = counts.max()
            print(f"Max Concurrent Symbols per Timestamp: {max_concurrent}")
            
            if max_concurrent > 1:
                print("MULTIPLE CONTRACTS DETECTED! Rolling logic required.")
        else:
             print("No 'symbol' column found. Is this already continuous?")

if __name__ == "__main__":
    inspect_dbn()
