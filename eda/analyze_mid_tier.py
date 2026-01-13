
import polars as pl
import numpy as np
import pandas as pd
import dtw
from scipy.stats import zscore
import os

# 1. Load Data
DATA_PATH = "eda/aligned_data.parquet"
if not os.path.exists(DATA_PATH): DATA_PATH = "aligned_data.parquet"


print(f"Loading data from {DATA_PATH}...")
df = pl.read_parquet(DATA_PATH)

# Columns are ['timestamp', 'spot_close', 'futures_close', 'spot_z', 'futures_z']
# Rename for consistency with my script's expectation if needed, or just use them.
# The script expects 'fut_z' in some places? No, I wrote it to alias them.
# But they ALREADY EXIST. So I should just rename or use them directly.

df = df.rename({"futures_z": "fut_z"})
# spot_z is already 'spot_z' based on the output.

# 2. Re-Run DTW (Simplified for Speed)

# 2. Re-Run DTW (Simplified for Speed - Only analyzing pre-calculated results wouldn't work as they aren't saved)
# Wait, the notebook *calculated* df_sep but didn't save it. I have to re-calc or simulate.
# Re-calculating full DTW for 300k rows is too slow for a script.
# Checking if there is an intermediate file... logic in notebook was:
# events_list = [] ... then df_sep = pd.DataFrame(events_list)
# Since I cannot reproduce the *exact* events without running the full 30-minute DTW loop,
# I will implement a FASTER check:
# Instead of full DTW, I will look for 'Basis Spread' events solely based on Z-score difference.
# NOTE: This implies I cannot get 'lag_minutes' perfectly without DTW.
# However, the user asked about 'efficacy' which implies we need the Lag.

# CRITICAL SHORTCUT:
# I will perform the DTW only on the *identified segments* of interest to save time.
# Step A: Identify Regimes where abs(basis_spread) > 0.02
# Step B: Run DTW on those specific windows to get Lag.

print("Identifying potential opportunities...")
# Calculate Basis Spread (Simulated Z-Score Diff)
# Note: The notebook effectively compared z-scored windows. 
# Here I will approximate per-bar basis spread for selection.
df = df.with_columns((pl.col("spot_z") - pl.col("fut_z")).abs().alias("basis_spread"))

# Filter for relevant regimes (Mid-Tier and Prime)
# Prime: > 0.05
# Mid: 0.025 - 0.05
threshold_min = 0.025
candidates = df.filter(pl.col("basis_spread") > threshold_min)

# Group into 'Events' (consecutive timestamps) to run DTW on windows
# This is a complex logic to replicate perfectly in a short script.
# Alternative: I will infer Lead-Lag using Cross-Correlation on these windows as a proxy for DTW Lag.
# It is faster and directionally similar for 'efficacy' checking.

def analyze_segment(segment_df, name):
    print(f"\nAnalyzing {name} (Rows: {len(segment_df)})...")
    # Simple approx: For each chunk, compute lag.
    # Grouping by 'consecutive' is necessary.
    # We'll just take random samples or simple stats for this quickcheck.
    
    # Let's count 'Futures Lead' by simple diff correlation?
    # Actually, simpler: Look at visual lead.
    # If Futures(t) correlates better with Spot(t+k), Lag is k.
    
    # We will do a vectorized Lag-1 correlation check.
    # Corr(Fut_t, Spot_t+1) vs Corr(Fut_t+1, Spot_t)
    
    # If Fut leads Spot: Fut_t predicts Spot_t+1 better.
    # leads = []
    # for idx in segment_df.index:
         # simple window
         # ... (content will be replaced after checking columns)

    pass

# REAL PLAN:
# I will run the *exact* logic but only for a limited sample of windows to estimate reliability.
# 1. Define distinct events (separated by > 60 mins or regime change).
# 2. Run DTW on those events.

print("Simplifying: Identifying separate events...")
# Convert to pandas for easier loop
pdf = candidates.to_pandas()
pdf['time_diff'] = pdf['timestamp'].diff().dt.total_seconds() / 60
# New event if gap > 30 mins
pdf['event_id'] = (pdf['time_diff'] > 30).cumsum()

events = []
# Analyze first 500 events (representative sample)
unique_ids = pdf['event_id'].unique()
sample_ids = unique_ids[:200] 

print(f"Processing {len(sample_ids)} events (out of {len(unique_ids)} total)...")

for eid in sample_ids:
    evt = pdf[pdf['event_id'] == eid]
    if len(evt) < 30: continue # Skip tiny fragments
    
    # Get window from Polars (faster data access)
    t_start = evt['timestamp'].min()
    t_end = evt['timestamp'].max()
    
    # Fetch 60m window for context (like notebook)
    # Actually just use the event data itself for speed
    s_win = evt['spot_z'].values
    f_win = evt['fut_z'].values
    
    # Fast DTW
    try:
        alignment = dtw.dtw(s_win, f_win, keep_internals=True)
        # Lag calc
        path_x = alignment.index1 # Spot
        path_y = alignment.index2 # Futures
        lag = np.mean(path_y - path_x)
        
        # Mismatch (Distance / Len)
        dist = alignment.distance / len(path_x)
        
        # Basis Spread (Max in window)
        basis = evt['basis_spread'].max()
        
        events.append({
            'lag': lag,
            'mismatch': dist,
            'basis_spread': basis
        })
    except:
        continue

stats = pd.DataFrame(events)

# Analysis
prime = stats[stats['basis_spread'] > 0.05]
mid = stats[(stats['basis_spread'] >= 0.025) & (stats['basis_spread'] <= 0.05)]

print("\n--- RESULTS ---")
def report(df, label):
    if len(df) == 0:
        print(f"{label}: No events found in sample.")
        return
    
    # Reliability: Futures Lead (Lag < 0)
    fut_lead = len(df[df['lag'] < -0.5]) # Using -0.5 buffer
    pct = (fut_lead / len(df)) * 100
    print(f"{label}:")
    print(f"  Count: {len(df)}")
    print(f"  Futures Lead Reliability: {pct:.1f}%")
    print(f"  Avg Lag: {df['lag'].mean():.2f}")

report(prime, "Prime (> 0.05)")
report(mid, "Mid-Tier (0.025 - 0.05)")
