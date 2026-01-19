
import polars as pl
from datetime import timedelta
import sys
import os

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../ftmo')))

def verify_filter():
    print("=== Verifying News Filter Effectiveness ===")
    
    # 1. Load Signals
    sig_path = 'src/ftmo/signals_2025.parquet'
    if not os.path.exists(sig_path):
        print("Signal file not found.")
        return
    df_sig = pl.read_parquet(sig_path).sort('timestamp')
    print(f"Loaded {len(df_sig)} signals.")
    
    # 2. Load Calendar
    cal_path = 'data/news_calendar_2025.csv'
    if not os.path.exists(cal_path):
        print("Calendar file not found.")
        return
    df_cal = pl.read_csv(cal_path)
    df_cal = df_cal.with_columns(pl.col('timestamp').str.to_datetime("%Y-%m-%d %H:%M:%S%z"))
    print(f"Loaded {len(df_cal)} news events.")
    
    # 3. Check for Violations
    violations = 0
    buffer = timedelta(minutes=30)
    
    print("\nChecking for signals inside Blackout Windows...")
    
    # Iterate events (fast enough for 38 events)
    for row in df_cal.iter_rows(named=True):
        evt_time = row['timestamp']
        name = row['event']
        
        start = evt_time - buffer
        end = evt_time + buffer
        
        # Count signals in this window
        # Polars filter
        sub = df_sig.filter(
            (pl.col('timestamp') >= start) & 
            (pl.col('timestamp') <= end)
        )
        
        count = len(sub)
        if count > 0:
            print(f"FAIL: Found {count} signals during {name} at {evt_time}!")
            print(sub.head())
            violations += count
            
    if violations == 0:
        print("\nSUCCESS: 0 Violations found.")
        print("The News Filter effectively blocked all trading during High Impact events.")
    else:
        print(f"\nFAIL: {violations} Violations found! Filter is not working.")

if __name__ == "__main__":
    verify_filter()
