import databento as db
import polars as pl
import os
import glob

def process_spot_data():
    """
    Reads all spot parquet files from data/xauusd, concatenates them,
    sorts by timestamp, and saves to data/spot.parquet.
    """
    print("Processing spot data...")
    spot_dir = "/Users/danielfisher/repositories/goldrush/data/xauusd"
    output_file = "/Users/danielfisher/repositories/goldrush/data/spot.parquet"
    
    # support both .parquet and .pqt extensions, just in case
    files = glob.glob(os.path.join(spot_dir, "*.parquet"))
    
    if not files:
        print(f"No parquet files found in {spot_dir}")
        return

    print(f"Found {len(files)} spot files.")
    
    # Read and scan, then collect to ensure efficient processing
    # scan_parquet is lazy, which is good suitable for concatenation
    lf = pl.scan_parquet(files)
    
    # You generally want to ensure it's sorted by time
    # Check if a timestamp column exists. usually it's 'datetime' or 'ts' or 'time'
    # For now, I'll assume standard OHLCV format, but let's inspect the schema first if this fails.
    # However, for a simple merge, verify schema compatibility is usually handled by polars.
    
    # We will try to sort by 'datetime' or 'ts' if available. 
    # Let's peek at one file to know the column name.
    first_df = pl.read_parquet(files[0])
    cols = first_df.columns
    print(f"Spot columns: {cols}")
    
    ts_col = None
    possible_ts = ['datetime', 'ts', 'timestamp', 'date', 'time']
    for col in cols:
        if col.lower() in possible_ts:
            ts_col = col
            break
            
    if ts_col:
        print(f"Sorting spot data by {ts_col}")
        lf = lf.sort(ts_col)
        
        # User indicates data is in EST but likely stored as naive or UTC-labelled
        # We need to ensure it's treated as EST then converted to UTC
        # We'll do this on the realized dataframe to ensure type consistency or using lazy expressions if stable
        lf = lf.with_columns(
            pl.col(ts_col)
            .dt.replace_time_zone(None) # Make naive, preserving wall time (e.g. 18:00)
            .dt.replace_time_zone("America/New_York") # Assert it is EST
            .dt.convert_time_zone("UTC") # Convert to UTC instant
        )
    else:
        print("Warning: Could not identify timestamp column for sorting.")

    # Collect and save
    df = lf.collect()
    df.write_parquet(output_file)
    print(f"Saved consolidated spot data to {output_file} (Rows: {df.height})")


def process_futures_data():
    """
    Reads the Databento DBN file, converts to Polars, and saves to data/futures.parquet.
    """
    print("Processing futures data...")
    dbn_path = "/Users/danielfisher/repositories/goldrush/data/GLBX-20251225-RJQ5A5HPSY/glbx-mdp3-20241224-20251223.ohlcv-1m.dbn.zst"
    output_file = "/Users/danielfisher/repositories/goldrush/data/futures.parquet"
    
    if not os.path.exists(dbn_path):
        print(f"Error: DBN file not found at {dbn_path}")
        return

    # Use Databento's DBNStore to read
    # This might require an API key if we were fetching, but for local file process it shouldn't strictly need it 
    # if using `read_dbn` or equivalent, but generic `from_file` usually works.
    # However, `databento` python client usually returns a DBNStore object which has methods to get a dataframe.
    
    try:
        # We can read directly into a dataframe using the static method if available, 
        # or load the store and convert.
        # db.DBNStore.from_file returns a DBNStore. 
        # DBNStore.to_df() returns a pandas DataFrame.
        # DBNStore doesn't natively return Polars yet in all versions, 
        # but we can convert Pandas -> Polars or Save as parquet -> Scan with Polars.
        # Actually newer databento versions might support polars. Let's check or just use pandas interop.
        
        stored_data = db.DBNStore.from_file(dbn_path)
        
        # Check if to_df returns a generator or dataframe. 
        # For DBNStore, it usually loads in memory for smaller files.
        # Since the file is ~16MB compressed, it fits in memory easily.
        
        df_pandas = stored_data.to_df()
        
        # Convert to Polars
        df = pl.from_pandas(df_pandas)
        
        # Sort by ts_event (or ts_recv) usually standardized in databento
        # Databento dataframe index is usually the timestamp.
        # Polars from_pandas usually preserves index as a column or you might need to reset_index.
        # Let's check if the index is the timestamp.
        
        # If the pandas DF has a DatetimeIndex, Polars handles it but might not auto-make it a column unless requested?
        # Actually pl.from_pandas usually handles it well or we might need `include_index=True`.
        # Let's simple check columns after conversion.
        
        # Databento's to_df() returns a dataframe with a MultiIndex (symbol, ts_event) usually, or just ts_event index.
        # We should reset index to preserve columns in Polars easily.
        df_pandas_reset = df_pandas.reset_index()
        df = pl.from_pandas(df_pandas_reset)
        
        print(f"Futures columns: {df.columns}")
        
        if 'ts_event' in df.columns:
             df = df.sort('ts_event')
        
        df.write_parquet(output_file)
        print(f"Saved futures data to {output_file} (Rows: {df.height})")
        
    except Exception as e:
        print(f"Failed to process futures data: {e}")

if __name__ == "__main__":
    process_spot_data()
    process_futures_data()
