
import polars as pl
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load Data
DATA_PATH = "eda/aligned_data_regimes.parquet"
try:
    df = pl.read_parquet(DATA_PATH)
except Exception as e:
    print(f"Error: {e}")
    exit(1)

# Sort and Extract Events
df = df.sort("timestamp")
is_regime_b = df["is_regime_b"].to_numpy() # Boolean mask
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

print(f"Total Regime B Events: {len(events)}")

# 2. Analyze Timestamps for News Correlation
news_likely_count = 0
strict_news_count = 0 
random_flow_count = 0

# Definition of News Windows (FTMO Restriction Zones)
# Typical High Impact: xx:00, xx:15, xx:30, xx:45
# Strict High Impact (NFP/CPI): 13:30 or 14:30 UTC depending on DST
# We will flag any event starting within +/- 2 minutes of these typical macro times

print("\n--- Event Timestamp Analysis ---")
results = []

for ev in events:
    start_idx = ev[0]
    ts = pd.to_datetime(df["timestamp"][int(start_idx)]) # UTC
    
    hour = ts.hour
    minute = ts.minute
    
    # Check minute clustering
    # News usually hits exactly at :00, :15, :30
    dist_to_00 = min(minute, 60 - minute)
    dist_to_15 = abs(minute - 15)
    dist_to_30 = abs(minute - 30)
    dist_to_45 = abs(minute - 45)
    
    min_dist = min(dist_to_00, dist_to_15, dist_to_30, dist_to_45)
    
    classification = "Random Flow"
    
    # Logic: If event starts within 3 mins of a quarter-hour, it's likely News/Macro driven
    if min_dist <= 3:
        classification = "News/Macro"
        news_likely_count += 1
        
        # Check specific Major USD windows (13:30, 14:30, 15:00, 19:00)
        # Allows for some summer/winter shift
        if hour in [13, 14, 15, 19] and (dist_to_30 <= 3 or dist_to_00 <= 3):
            strict_news_count += 1
            classification = "Major USD News"
    else:
        random_flow_count += 1
        
    results.append({
        "time": ts.strftime("%Y-%m-%d %H:%M"),
        "minute": minute,
        "classification": classification,
        "price_move": "N/A" # Could pull price if needed
    })

df_res = pd.DataFrame(results)

print(f"\nSummary:")
print(f"Total Events: {len(events)}")
print(f"News/Macro Associated (xx:00, :15, :30 +/- 3m): {news_likely_count} ({news_likely_count/len(events)*100:.1f}%)")
print(f"  -> of which Major USD News (CPI/NFP/Fed): {strict_news_count}")
print(f"Random/Flow Associated (Mid-window): {random_flow_count} ({random_flow_count/len(events)*100:.1f}%)")

print("\nDetailed Event Classification:")
print(df_res["classification"].value_counts())

print("\nSample 'Random Flow' Events (Tradable on FTMO):")
print(df_res[df_res["classification"] == "Random Flow"].head(10))

# 3. FTMO Safety Rating
pct_safe = (random_flow_count / len(events)) * 100
print(f"\nFTMO Safety Rating: {pct_safe:.1f}% of dislocations are outside standard news windows.")

# Plot
plt.figure(figsize=(8, 8))
labels = ['News/Macro (Restricted?)', 'Random Flow (Safe)']
sizes = [news_likely_count, random_flow_count]
colors = ['red', 'green']
plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
plt.title("Regime B Events: News vs. Random Flow")
plt.savefig("regime_b_news_split.png")
