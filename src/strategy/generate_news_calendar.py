
import pandas as pd
import pytz
from datetime import datetime

def generate_calendar():
    print("Generating 2025 News Calendar (UTC)...")
    
    events = []
    
    # helper
    eastern = pytz.timezone('US/Eastern')
    utc = pytz.utc
    
    def add_event(date_str, time_str, event_name, currency='USD'):
        # Parse Local
        dt_str = f"{date_str} {time_str}"
        dt = datetime.strptime(dt_str, "%Y-%m-%d %H:%M")
        # Localize
        dt_local = eastern.localize(dt)
        # Convert to UTC
        dt_utc = dt_local.astimezone(utc)
        
        events.append({
            'timestamp': dt_utc,
            'currency': currency,
            'event': event_name,
            'impact': 'High'
        })

    # --- FOMC (14:00 ET) ---
    fomc_dates = [
        "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18",
        "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10"
    ]
    for d in fomc_dates:
        add_event(d, "14:00", "FOMC Statement")
        add_event(d, "14:30", "FOMC Press Conference")

    # --- CPI (08:30 ET) ---
    cpi_dates = [
        "2025-01-15", "2025-02-12", "2025-03-12", "2025-04-10",
        "2025-05-13", "2025-06-11", "2025-07-15", "2025-08-12",
        "2025-09-11", "2025-10-24", "2025-11-13", "2025-12-18"
    ]
    for d in cpi_dates:
        add_event(d, "08:30", "CPI (YoY)")

    # --- NFP (08:30 ET) ---
    # Note: Shutdown gaps filled by Dec 16
    nfp_dates = [
        "2025-01-10", "2025-02-07", "2025-03-07", "2025-04-04",
        "2025-05-02", "2025-06-06", "2025-07-03", "2025-08-01",
        "2025-09-05", 
        "2025-12-16" # Post-shutdown release
    ]
    for d in nfp_dates:
        add_event(d, "08:30", "Non-Farm Employment Change")
        
    # Create DataFrame
    df = pd.DataFrame(events)
    df = df.sort_values('timestamp')
    
    output_path = 'data/news_calendar_2025.csv'
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} events to {output_path}")
    print(df.head())

if __name__ == "__main__":
    generate_calendar()
