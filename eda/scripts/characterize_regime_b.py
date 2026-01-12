
import polars as pl
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# 1. Load Data
DATA_PATH = "eda/aligned_data_regimes.parquet"
print(f"Loading data from {DATA_PATH}...")
try:
    df = pl.read_parquet(DATA_PATH)
except:
    print("Data not found.")
    exit(1)

# Ensure sorted by time
df = df.sort("timestamp")

# 2. Extract Events
# Convert boolean mask to event list
is_regime_b = df["is_regime_b"].to_numpy()
indices = np.where(is_regime_b)[0]

events = []
if len(indices) > 0:
    current_evt = [indices[0]]
    for i in indices[1:]:
        if i == current_evt[-1] + 1:
            current_evt.append(i)
        else:
            events.append(current_evt)
            current_evt = [i]
    events.append(current_evt)

print(f"Found {len(events)} Regime B events.")

# 3. Calculate Metrics per Event
event_stats = []

# Pre-fetch columns as numpy for speed
prices = df["spot_close"].to_numpy()
timestamps = df["timestamp"].to_numpy() # datetime64[ns]

for ev in events:
    start_idx = ev[0]
    end_idx = ev[-1]
    
    # Timing
    start_time = pd.to_datetime(timestamps[start_idx])
    duration_sec = (end_idx - start_idx + 1) * 1 # assuming 1s bars if index roughly maps, actually 1s bars
    
    # Price Move
    p_start = prices[start_idx]
    p_end = prices[end_idx]
    p_max = np.max(prices[start_idx:end_idx+1])
    p_min = np.min(prices[start_idx:end_idx+1])
    
    price_delta = p_end - p_start
    price_range = p_max - p_min
    
    event_stats.append({
        "start_time": start_time,
        "hour": start_time.hour,
        "duration_sec": duration_sec,
        "price_delta": price_delta,
        "abs_price_delta": abs(price_delta),
        "price_range": price_range
    })

df_events = pd.DataFrame(event_stats)

# 4. Summary Statistics
print("\n--- Move Size Characteristics ---")
print(f"Avg Price Range (High-Low) during Event: ${df_events['price_range'].mean():.2f}")
print(f"Median Price Range: ${df_events['price_range'].median():.2f}")
print(f"Max Price Range: ${df_events['price_range'].max():.2f}")

print(f"Avg Directional Move (Abs Delta): ${df_events['abs_price_delta'].mean():.2f}")

# 5. Timing Analysis
print("\n--- Intraday Timing Analysis ---")
hourly_counts = df_events['hour'].value_counts().sort_index()

# Plot Timing
plt.figure(figsize=(10, 5))
hourly_counts.plot(kind='bar', color='orange', edgecolor='black')
plt.title("Regime B Frequency by Hour of Day (UTC)")
plt.xlabel("Hour (UTC)")
plt.ylabel("Number of Events")
plt.grid(axis='y', alpha=0.3)
plt.savefig("regime_b_timing.png")
print("Saved Intraday Plot to regime_b_timing.png")

# Plot Move Size
plt.figure(figsize=(10, 5))
plt.hist(df_events['price_range'], bins=30, color='green', edgecolor='black', alpha=0.7)
plt.title("Distribution of Price Moves (High-Low Range) in Regime B")
plt.xlabel("Price Range ($)")
plt.ylabel("Frequency")
plt.savefig("regime_b_movesize.png")
print("Saved Move Size Plot to regime_b_movesize.png")

# Top Hours Table
print("\nMost Frequent Hours (UTC):")
print(hourly_counts.sort_values(ascending=False).head(5))
