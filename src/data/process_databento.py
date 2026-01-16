
import databento as db
import pandas as pd
import polars as pl
import os
import re

MONTH_CODES = {
    'F': 1, 'G': 2, 'H': 3, 'J': 4, 'K': 5, 'M': 6,
    'N': 7, 'Q': 8, 'U': 9, 'V': 10, 'X': 11, 'Z': 12
}

def parse_expiry(symbol):
    # Format: GCZ5 (Gold Dec 2025? No, usually single digit year)
    # Databento symbols from inspection: 'GCG5', 'GCJ5', 'RPH5' (wait RPH5?), 'SIH5'
    # Assume Root + Month + YearDigit
    # Regex: [A-Z]+([FGHJKMNQUVXZ])(\d{1,2})$
    match = re.search(r'([FGHJKMNQUVXZ])(\d)$', symbol)
    if not match:
        return 999999 # Unknown/Far
        
    month_char = match.group(1)
    year_digit = int(match.group(2))
    
    # Year: 5 -> 2025. 
    # Current context is 2025, but data might span years.
    # Databento is usually precise.
    # Let's assume year is 2020 + digit.
    # 5 -> 2025. 6 -> 2026.
    
    year = 2020 + year_digit
    if year_digit < 3: # G3 -> 2023? Maybe 2030? Let's assume typical near future.
        pass # 2023 is past?
    
    month = MONTH_CODES.get(month_char, 13)
    
    return year * 100 + month

def process_databento_files():
    data_dir = "data"
    files = {
        "gold": "gold.dbn.zst",
        "silver": "silver.dbn.zst",
        "copper": "copper.dbn.zst",
        "eur_futures": "eur_futures.dbn.zst"
    }
    
    dfs = {}
    
    print("Processing Databento Files with Rolling Logic...")
    
    for name, filename in files.items():
        path = os.path.join(data_dir, filename)
        if not os.path.exists(path):
            continue
            
        print(f"Reading {name} from {path}...")
        stored_data = db.DBNStore.from_file(path)
        df = stored_data.to_df()
        
        # Ensure timestamp is a column
        df = df.reset_index()
        # DBNStore.to_df() usually sets index to ts_event or ts_recv
        # After reset_index, check columns
        if 'ts_event' in df.columns:
            ts_col = 'ts_event'
        elif 'ts_recv' in df.columns:
            ts_col = 'ts_recv'
        else:
             # Find first datetime column
             dt_cols = df.select_dtypes(include=['datetime64', 'datetime64[ns, UTC]']).columns
             if len(dt_cols) > 0:
                 ts_col = dt_cols[0]
             else:
                 print(f"Error: No timestamp column found in {name}")
                 continue
                 
        print(f"  using timestamp column: {ts_col}")
        
        # 1. Filter Spreads
        # Remove symbols containing '-'
        original_len = len(df)
        df = df[~df['symbol'].str.contains('-')]
        print(f"  filtered spreads: {original_len} -> {len(df)}")
        
        # 1b. Filter by Price Sanity - per-metal thresholds
        # Gold: >$1000/oz, Silver: >$10/oz, Copper: >$1/lb
        price_thresholds = {"gold": 1000, "silver": 10, "copper": 1}
        threshold = price_thresholds.get(name, 0)
        pre_price_filter = len(df)
        df = df[df['close'] > threshold]
        print(f"  price sanity filter (>{threshold}): {pre_price_filter} -> {len(df)}")
        
        # 2. Parse Expiry
        # We need to sort by expiry date to find "Front"
        # Extract expiry key (YYYYMM)
        df['expiry_key'] = df['symbol'].apply(parse_expiry)
        
        # 3. Sort by Timestamp then Expiry
        df[ts_col] = pd.to_datetime(df[ts_col]) # Ensure datetime
        
        # Sort: Primary=Time, Secondary=Expiry (Ascending)
        # So first row for a timestamp is the nearest expiry
        df = df.sort_values(by=[ts_col, 'expiry_key'])
        
        # 4. Drop Duplicates (Keep Front)
        # Keep first occurrence of each timestamp
        deduped = df.drop_duplicates(subset=[ts_col], keep='first')
        print(f"  deduplicated (front contract): {len(df)} -> {len(deduped)}")
        
        # 5. Resample
        deduped = deduped.set_index(ts_col)
        
        agg_dict = {
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        }
        available_cols = {k: v for k, v in agg_dict.items() if k in deduped.columns}
        
        df_resampled = deduped.resample('1min').agg(available_cols).dropna()
        
        # Reset Index
        df_resampled = df_resampled.reset_index().rename(columns={ts_col: 'timestamp'})
        
        # Save Parquet
        out_path = os.path.join(data_dir, f"{name}.parquet")
        pl_df = pl.from_pandas(df_resampled)
        pl_df.write_parquet(out_path)
        print(f"  saved {name} to {out_path}")
        
        # Prepare for Merge
        df_renamed = pl_df.rename({
            "close": f"{name}_close",
            "open": f"{name}_open",
            "high": f"{name}_high",
            "low": f"{name}_low",
            "volume": f"{name}_volume"
        })
        dfs[name] = df_renamed
        
    # Merge and Save Clique
    if len(dfs) >= 3:
        print("Merging Metal Clique Dataset...")
        master_df = dfs["gold"]
        for name in ["silver", "copper"]:
            master_df = master_df.join(dfs[name], on="timestamp", how="inner")
        
        master_df = master_df.sort("timestamp")
        clique_path = os.path.join(data_dir, "metal_clique.parquet")
        master_df.write_parquet(clique_path)
        print(f"Saved Metal Clique to {clique_path}")
        print(master_df.head())

if __name__ == "__main__":
    process_databento_files()
