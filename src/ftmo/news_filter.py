
import polars as pl
import pandas as pd
from datetime import timedelta
import os

class NewsFilter:
    """
    Handles FTMO News Trading Restrictions with strict buffering.
    Default Buffer: 30 minutes before and after.
    """
    
    def __init__(self, calendar_path='data/news_calendar_2025.csv'):
        self.news_df = None
        self.load_data(calendar_path)
        
    def load_data(self, filepath):
        if not os.path.exists(filepath):
            print(f"Warning: News calendar not found at {filepath}")
            return
            
        try:
            # Load CSV
            # Format: timestamp (UTC), currency, event, impact
            df = pl.read_csv(filepath)
            
            # Ensure timestamp is datetime
            df = df.with_columns(pl.col('timestamp').str.to_datetime("%Y-%m-%d %H:%M:%S%z"))
            
            self.news_df = df.sort('timestamp')
            print(f"NewsFilter loaded {len(self.news_df)} high-impact events.")
            
        except Exception as e:
            print(f"Failed to load news data: {e}")
            
    def get_blackout_windows(self, timestamp_arr, currencies=['USD'], buffer_minutes=30):
        """
        Efficiently find restricted indices for an array of timestamps.
        Returns a boolean mask (True = Restricted/Unsafe).
        """
        if self.news_df is None:
            return [False] * len(timestamp_arr)
            
        # Filter relevant news
        # For Titan FX, almost everything is USD based (EURUSD, GBPUSD).
        # We enforce USD news blocks EVERYTHING if USD is in the pair.
        # Currently the calendar only has USD news (NFP, CPI, FOMC).
        # So we block EVERYTHING during these times.
        
        # We can implement a binary search or simply iterate events if small number (38 events).
        # 38 events is tiny. Iteration is fastest.
        
        restricted_mask = [False] * len(timestamp_arr)
        
        # Convert to series for easier handling? Or iterate?
        # Polars efficiency:
        # We can create a list of ranges: [(start, end), ...]
        # Then check if timestamp is in any range.
        
        ranges = []
        buffer = timedelta(minutes=buffer_minutes)
        
        for row in self.news_df.iter_rows(named=True):
            if row['currency'] in currencies:
                evt_time = row['timestamp']
                ranges.append((evt_time - buffer, evt_time + buffer))
                
        # Now apply to timestamps
        # If timestamp array is sorted, this is easy.
        # But let's assume unsorted.
        
        # Actually, caller might pass single timestamp or array.
        # Let's optimize for dataframe filtering in gen_ftmo_signals.
        pass 
    
    def apply_filter(self, df, timestamp_col='timestamp', pair_col='pair', buffer_minutes=30):
        """
        Applies filter to a Polars DataFrame.
        Adds 'news_restricted' boolean column.
        """
        if self.news_df is None:
            return df.with_columns(pl.lit(False).alias('news_restricted'))
            
        # We only have USD news in our calendar currently.
        # All Titan pairs contain USD (EURUSD, GBPUSD, etc) or are correlated.
        # Safer to block ALL pairs during USD high impact news.
        
        # Build a list of blackout intervals
        buffer = timedelta(minutes=buffer_minutes)
        
        # Create a boolean mask initialized to False
        # We can do this by joining? Or using `is_between`?
        # Polars doesn't have `is_in_range` for multiple ranges easily without join_asof.
        
        # Approach: Create a "Hazard" dataframe with start/end times.
        # Perform a non-equi join or simply iterate if small.
        # 38 events is very small.
        # Let's use an expression builder.
        
        # expr = (col(ts) >= start1 & col(ts) <= end1) | (col(ts) >= start2 ...)
        # 38 OR clauses is fine for Polars.
        
        expr = pl.lit(False)
        
        for row in self.news_df.iter_rows(named=True):
            evt_time = row['timestamp']
            start = evt_time - buffer
            end = evt_time + buffer
            
            expr = expr | (pl.col(timestamp_col) >= start) & (pl.col(timestamp_col) <= end)
            
        return df.with_columns(expr.alias('news_restricted'))

