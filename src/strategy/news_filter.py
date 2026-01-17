
import polars as pl
from datetime import timedelta
import re

class NewsFilter:
    """
    Handles FTMO News Trading Restrictions.
    Rule: No execution 2 minutes before to 2 minutes after high-impact news.
    """
    
    # Event mapping based on User provided list
    # Format: Currency -> [List of substrings to match in event name]
    EVENT_RULES = {
        'USD': [
            'Federal Funds Rate', 'FOMC', 'Non-Farm Employment', 'Non-Farm Payrolls', 
            'Unemployment Rate', 'GDP', 'CPI', 'Consumer Price Index'
        ],
        'EUR': [
            'Main Refinancing Rate', 'Monetary Policy Statement', 'ECB Press Conference'
        ],
        'GBP': [
            'Official Bank Rate', 'MPC', 'CPI', 'Consumer Price Index'
        ],
        'CAD': [
            'Overnight Rate', 'BOC', 'CPI', 'Consumer Price Index', 'Employment Change', 'Unemployment Rate'
        ],
        'AUD': [
            'Cash Rate', 'RBA', 'Employment Change', 'Unemployment Rate', 'CPI', 'GDP'
        ],
        'NZD': [
            'Official Cash Rate', 'RBNZ', 'Employment Change', 'Unemployment Rate', 'CPI', 'GDP'
        ],
        'CHF': [
            'SNB Policy Rate', 'Libor Rate', 'Swiss National Bank'
        ],
        'OIL': [
            'Crude Oil Inventories'
        ]
    }
    
    def __init__(self, filepath=None):
        self.news_df = None
        if filepath:
            self.load_data(filepath)
            
    def load_data(self, filepath):
        """
        Load news data from CSV/Parquet.
        Expected columns: 'timestamp', 'currency', 'event', 'impact'
        """
        try:
            if filepath.endswith('.csv'):
                df = pl.read_csv(filepath)
            else:
                df = pl.read_parquet(filepath)
                
            # Normalize columns
            df = df.rename({c: c.lower() for c in df.columns})
            
            # Ensure timestamp is datetime
            if 'timestamp' in df.columns:
                df = df.with_columns(pl.col('timestamp').cast(pl.Datetime))
                
            # Filter for High Impact only (usually 'High', 'Red')
            # Adjust based on actua data format
            if 'impact' in df.columns:
                df = df.filter(pl.col('impact').str.to_lowercase().is_in(['high', 'red', 'critical']))
                
            self.news_df = df.sort('timestamp')
            print(f"NewsFilter loaded {len(self.news_df)} high-impact events.")
            
        except Exception as e:
            print(f"Failed to load news data: {e}")
            self.news_df = None

    def get_blackout_windows(self, pair, start_time, end_time):
        """
        Get list of (start, end) blackout tuples for a specific pair within a time range.
        Blackout = Event Time +/- 2 minutes.
        """
        if self.news_df is None:
            return []
            
        currencies = [pair[:3], pair[3:]]
        relevant_events = []
        
        # Filter dataframe for time range first (optimization)
        subset = self.news_df.filter(
            (pl.col('timestamp') >= start_time - timedelta(minutes=5)) &
            (pl.col('timestamp') <= end_time + timedelta(minutes=5))
        )
        
        # Check matching currency and event description
        blackouts = []
        
        for row in subset.iter_rows(named=True):
            curr = row['currency']
            event = row['event']
            
            if curr not in currencies:
                continue
                
            # Check if event matches restricted list
            rules = self.EVENT_RULES.get(curr, [])
            if any(r.lower() in event.lower() for r in rules):
                # Restricted Event Found
                evt_time = row['timestamp']
                b_start = evt_time - timedelta(minutes=2)
                b_end = evt_time + timedelta(minutes=2)
                blackouts.append((b_start, b_end))
                
        return blackouts

    def is_restricted(self, pair, timestamp):
        """Check if a specific time is inside a blackout window."""
        # Simple implementation using get_blackout_windows logic 
        # (optimize for single point check later if needed)
        windows = self.get_blackout_windows(pair, timestamp, timestamp)
        for start, end in windows:
            if start <= timestamp <= end:
                return True
        return False
        
    def get_next_blackout(self, pair, current_time):
        """Return the start time of the next restricted news event."""
        if self.news_df is None:
            return None
            
        currencies = [pair[:3], pair[3:]]
        
        # Look ahead 24 hours
        subset = self.news_df.filter(
            (pl.col('timestamp') > current_time) &
            (pl.col('timestamp') <= current_time + timedelta(hours=24))
        ).sort('timestamp')
        
        for row in subset.iter_rows(named=True):
            curr = row['currency']
            event = row['event']
            
            if curr in currencies:
                 rules = self.EVENT_RULES.get(curr, [])
                 if any(r.lower() in event.lower() for r in rules):
                     return row['timestamp'] - timedelta(minutes=2)
                     
        return None
