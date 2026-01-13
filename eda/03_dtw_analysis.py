#!/usr/bin/env python
# coding: utf-8

# # EDA 03: Dynamic Time Warping (DTW) & Regime Analysis
# 
# ## Objective
# To characterize market dislocations (Regime B) by measuring the non-linear alignment between Spot and Futures prices. We specifically look for **Futures Leading Spot** (Negative Lag) events, as these allow for tradeable arbitrage on spot platforms.
# 
# ### Key Concepts
# - **Regime A:** Normal synchronized flow (Low DTW Distance).
# - **Regime B:** Dislocated flow (High DTW Distance).
# - **Directionality:** We use 'Signed Lag' to determine if Futures led Spot. 
#   - **CRITICAL UPDATE:** Empirical verification shows **Positive Lag** (Spot Index - Fut Index > 0) implies Futures Lead. This is because Spot is "behind" (higher index) matching with Futures "ahead" (lower index).

# In[1]:


import polars as pl
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import dtw
from scipy.stats import zscore
import os

sns.set_theme(style="darkgrid")
# get_ipython().run_line_magic('matplotlib', 'inline') # Commented out for script execution

print("Libraries imported.")


# ## 1. Data Loading & Preprocessing
# We load the aligned 1-minute data and compute Z-scores for normalized comparison.

# In[2]:


DATA_PATH = "eda/aligned_data.parquet"
if not os.path.exists(DATA_PATH):
    DATA_PATH = "aligned_data.parquet"

if os.path.exists(DATA_PATH):
    df = pl.read_parquet(DATA_PATH)
    print(f"Data Loaded: {df.shape}")

    # Z-Score Normalization
    # NOTE: We DO NOT apply global Z-score here to avoid lookahead bias.
    # We will normalize locally within the rolling window.
    df = df.drop_nulls()
    print("Data Loaded. Proceeding to Rolling Analysis.")

    # Drop nulls
    df = df.drop_nulls()
    print("Data Z-Scored.")
else:
    print(f"Error: {DATA_PATH} not found.")


# ## 2. Rolling DTW Analysis
# We compute the DTW distance over a rolling 1-hour window to identify dislocation regimes.

# In[3]:


# Parameters
WINDOW_SIZE = 60 # 1 hour
STEP = 10 

spot_close = df["spot_close"].to_numpy()
fut_close = df["futures_close"].to_numpy()
timestamps = df["timestamp"].to_numpy()

distances = []
times = []

if len(spot_close) > WINDOW_SIZE:
    print("Running Rolling DTW with Local Z-Score...")
    for i in range(0, len(spot_close) - WINDOW_SIZE, STEP):
        s_win = spot_close[i : i+WINDOW_SIZE]
        f_win = fut_close[i : i+WINDOW_SIZE]
        
        # Local Z-Normalization (Critical Fix for Lookahead Bias)
        s_win_z = (s_win - np.mean(s_win)) / (np.std(s_win) + 1e-9)
        f_win_z = (f_win - np.mean(f_win)) / (np.std(f_win) + 1e-9)
        
        try:
            d = dtw.dtw(s_win_z, f_win_z, distance_only=True).distance
            distances.append(d)
            times.append(timestamps[i + WINDOW_SIZE // 2]) 
        except:
            pass
else:
    print("Not enough data for rolling DTW.")

dtw_res = pd.DataFrame({"timestamp": times, "dtw_dist": distances})
if not dtw_res.empty:
    dtw_res["timestamp"] = pd.to_datetime(dtw_res["timestamp"])
    # Localize DTW score as well (though it's derived from local stats, normalizing the score globally is still risky for regime detection, but standard practice for anomaly scoring. Ideally we'd use a rolling quantile.)
    # For now, we keep global Z on the score but acknowledge it's a secondary effect.
    dtw_res["dtw_dist"] = (dtw_res["dtw_dist"] - dtw_res["dtw_dist"].mean()) / dtw_res["dtw_dist"].std()

    plt.figure(figsize=(14, 6))
    plt.plot(dtw_res["timestamp"], dtw_res["dtw_dist"], label="DTW Distance (Z)", color="purple")
    plt.axhline(0.5, color="red", linestyle="--", label="Regime B Threshold")
    plt.title("Rolling DTW Distance: Quantifying Market Coupling (Rolling Z-Score Input)")
    plt.legend()
    # plt.show()


# ## 3. Dislocation Events (Regime B)
# We extract discrete events where the distance exceeds the threshold.

# In[4]:


if not dtw_res.empty:
    dtw_res["regime"] = dtw_res["dtw_dist"].apply(lambda x: "B" if x > 0.5 else "A")
    regime_b = dtw_res[dtw_res["regime"] == "B"]

    # Event Grouping
    regime_b["group"] = (regime_b["timestamp"].diff().dt.total_seconds() > (STEP * 60 * 2)).cumsum()
    events_list = [group for _, group in regime_b.groupby("group")]

    print(f"Total Dislocation Events Identified: {len(events_list)}")


# ## 4. Move Size Analysis

# In[5]:


event_details = []

for ev_grp in events_list:
    start_time = ev_grp["timestamp"].min()
    end_time = ev_grp["timestamp"].max()

    if start_time.tzinfo is None: start_time = start_time.tz_localize("UTC")
    if end_time.tzinfo is None: end_time = end_time.tz_localize("UTC")

    mask = (df["timestamp"] >= start_time) & (df["timestamp"] <= end_time)
    sub = df.filter(mask)

    if len(sub) > 0:
        prices = sub["spot_close"].to_numpy()
        start_price = prices[0]
        end_price = prices[-1]

        # Calculate MFE (Max Favorable Excursion) and MAE (Max Adverse Excursion)
        # Assuming we follow the "Futures Lead" direction.
        # However, at this stage in the loop we don't know the lag direction yet for sure without the DTW calc.
        # So we will store raw price series data or calculate generically relative to start.
        
        # We will calculate specifics in the filtering loop where we have lag_minutes.
        
        event_details.append({
            "start": start_time,
            "hour": start_time.hour,
            "price_range": prices.max() - prices.min(),
            "directional_move": end_price - start_price,
            "max_excursion": (prices - start_price).max() if (end_price > start_price) else (prices - start_price).min()
        })

df_ev_stats = pd.DataFrame(event_details)
if not df_ev_stats.empty:
    print(f"Median Price Move during Regime B: ${df_ev_stats['price_range'].median():.2f}")


# ## 5. Directional Quality Filter
# 
# ### Time Resolution Correction
# Since our data is sampled at **1-minute intervals**, each 'step' in the DTW path represents exactly **1 minute**.
# - **Signed Lag > 0 (Minutes):** Futures Lead. Futures are "ahead" in the stream, so Spot matches a past Futures point.
# - **Signed Lag < 0 (Minutes):** Spot Leads. Futures are lagging.
# 
# ### The 'Dynamic' Nature of DTW
# While DTW allows for non-linear 'warping' (one series slowing down or speeding up), the average index deviation (Signed Lag) still maps directly to the cumulative time difference (Minutes).

# In[6]:


# --- ANALYZE INDIVIDUAL DISLOCATIONS ---
separation_data = []

# Assuming 'events_list' and 'df' (aligned_data) are already defined in previous cells
for ev_grp in events_list:
    try:
        start_time = ev_grp["timestamp"].min()
        end_time = ev_grp["timestamp"].max()

        # Timezone handling consistent with data loading
        if start_time.tzinfo is None: start_time = start_time.tz_localize("UTC")
        if end_time.tzinfo is None: end_time = end_time.tz_localize("UTC")

        mask = (df["timestamp"] >= start_time) & (df["timestamp"] <= end_time)
        sub = df.filter(mask)

        if len(sub) > 0:
            # Use Z-scored values for DTW shape alignment (computed locally)
            s_local = sub["spot_close"].to_numpy()
            f_local = sub["futures_close"].to_numpy()
            s_z = (s_local - s_local.mean()) / (s_local.std() + 1e-9)
            f_z = (f_local - f_local.mean()) / (f_local.std() + 1e-9)

            # Calculate move size (range) using raw prices
            p_max = max(sub["spot_close"].max(), sub["futures_close"].max())
            p_min = min(sub["spot_close"].min(), sub["futures_close"].min())
            move_size = p_max - p_min
            
            # Directional Move
            dir_move = sub["spot_close"].to_numpy()[-1] - sub["spot_close"].to_numpy()[0]

            # Mismatch (DTW Distance) - measure of shape alignment quality
            alignment = dtw.dtw(f_z, s_z, keep_internals=True)
            mismatch = alignment.distance / len(s_z)

            # Calculate signed lag in minutes
            # CORRECTED LOGIC: Positive Lag (idx_spot > idx_fut) => Futures Lead
            lag_minutes = (alignment.index2.mean() - alignment.index1.mean()) * 1.0  
            # Note: dtw(f, s) -> index1 is f, index2 is s.
            # So index2 (s) - index1 (f). If s is ahead (higher index), result is positive. This means s matches past f. Futures Lead.

            # Basis Spread - max deviation in local Z-score units
            basis_spread = np.max(np.abs(s_z - f_z))

            # --- PROFITABILITY METRICS (MFE/MAE) ---
            # Assumption: If Futures Lead (Lag > 0), we assume Spot will follow Futures.
            # If F_z > S_z => Futures are above Spot => Spot should rise => LONG
            # If F_z < S_z => Futures are below Spot => Spot should fall => SHORT
            # We determine "Trade Direction" based on the initial Z-score delta.
            
            initial_z_spread = f_z[0] - s_z[0]
            trade_dir = 1 if initial_z_spread > 0 else -1 # 1 = Long, -1 = Short
            
            prices = sub["spot_close"].to_numpy()
            entry_price = prices[0]
            
            if trade_dir == 1: # Long
                mfe = prices.max() - entry_price # Max Profit
                mae = prices.min() - entry_price # Max Drawdown (Negative)
                final_pnl = prices[-1] - entry_price
            else: # Short
                mfe = entry_price - prices.min() # Max Profit (Price goes down)
                mae = entry_price - prices.max() # Max Drawdown (Price goes up, outcome negative)
                final_pnl = entry_price - prices[-1]

            separation_data.append({
                "timestamp": start_time,
                "lag_minutes": lag_minutes,
                "mismatch": mismatch,
                "basis_spread": basis_spread,
                "duration": len(sub),
                "move_size": move_size,
                "dir_move": dir_move,
                "trade_dir": trade_dir,
                "mfe": mfe,
                "mae": mae,
                "final_pnl": final_pnl
            })
    except Exception as e:
        continue

df_sep = pd.DataFrame(separation_data)

if not df_sep.empty:
    plt.figure(figsize=(12, 8))
    sc = plt.scatter(df_sep["lag_minutes"], df_sep["mismatch"], c=df_sep["duration"], cmap="viridis", s=120, edgecolors="black", alpha=0.9)
    plt.colorbar(sc, label="Duration (min)")

    plt.title("Dislocation Quality: Lead Direction (Minutes) vs Shape Mismatch", fontsize=14)
    plt.xlabel("<-- Spot Lead (IGNORE) | Futures Lead (TRADEABLE, Positive Lag) -->\nSigned Lag (Minutes)", fontsize=12)
    plt.ylabel("Shape Mismatch (Correlation Risk) -->", fontsize=12)

    plt.axvline(0, color="black", linestyle="-", linewidth=2)
    plt.axhline(df_sep["mismatch"].median(), color="gray", linestyle=":", alpha=0.5)
    plt.grid(True, alpha=0.3)
    plt.show()

    # Filter for zoomed plot (Futures Lead = Positive Lag > 0)
    df_zoom = df_sep[(df_sep['lag_minutes'] > 0) & (df_sep['lag_minutes'] <= 30)]
    if not df_zoom.empty:
        # Move statistics for short lags
        mean_move = df_zoom['move_size'].mean()
        mean_dir_move = df_zoom['dir_move'].mean()
        sigma_move = df_zoom['move_size'].std()
        print(f"\n--- Move Statistics (Futures Leading, Lags <= 30 min) ---")
        print(f"Mean Move Range: ${mean_move:.4f}")
        print(f"Mean Directional Move: ${mean_dir_move:.4f}")
        print(f"Total Futures Lead Events: {len(df_zoom)}")

        # --- STRATEGY SIMULATION (Futures Lead Events) ---
        print("\n--- Strategy Profitability Simulation (Futures Lead) ---")
        
        # 1. Trend Following (Hold to End)
        avg_trend_pnl = df_zoom['final_pnl'].mean()
        win_rate_trend = len(df_zoom[df_zoom['final_pnl'] > 0]) / len(df_zoom)
        print(f"\n1. Trend Strategy (Hold to End):")
        print(f"   Avg PnL: ${avg_trend_pnl:.2f}")
        print(f"   Win Rate: {win_rate_trend:.1%}")
        
        # 2. Mean Reversion (Fade the Signal)
        # Simply inverse the Trend PnL
        avg_mr_pnl = -avg_trend_pnl
        win_rate_mr = len(df_zoom[df_zoom['final_pnl'] < 0]) / len(df_zoom)
        print(f"\n2. Mean Reversion (Fade Signal):")
        print(f"   Avg PnL: ${avg_mr_pnl:.2f}")
        print(f"   Win Rate: {win_rate_mr:.1%}")
        
        # 3. Fixed Target Scalping ($10 TP / $5 SL)
        tp = 10.0
        sl = -5.0
        
        def calculate_scalp_outcome(row):
            # Check if MAE hits SL first or MFE hits TP first
            # Simplified: If MAE < SL (i.e. drawdown exceeds $5), stopped out.
            # Else if MFE > TP, take profit.
            # Else close at end.
            
            # NOTE: We don't have tick data here to know WHICH happened first if both happened.
            # We will take a conservative approach: If MAE hit SL, it's a loss, regardless of MFE.
            if row['mae'] <= sl:
                return sl
            elif row['mfe'] >= tp:
                return tp
            else:
                return row['final_pnl']
                
        scalp_pnl = df_zoom.apply(calculate_scalp_outcome, axis=1)
        avg_scalp_pnl = scalp_pnl.mean()
        win_rate_scalp = len(scalp_pnl[scalp_pnl > 0]) / len(scalp_pnl)
        
        print(f"\n3. Scalp Strategy (TP ${tp} / SL ${abs(sl)}):")
        print(f"   Avg PnL: ${avg_scalp_pnl:.2f}")
        print(f"   Win Rate: {win_rate_scalp:.1%}")
        
        # 4. Ideal (Perfect Foresight MFE Capture - Theoretical Cap)
        avg_mfe = df_zoom['mfe'].mean()
        print(f"\n4. Theoretical Max Potential (Avg MFE):")
        print(f"   Avg MFE: ${avg_mfe:.2f} (This is the potential 'meat' in the move)")


# In[7]:


# --- SENSITIVITY ANALYSIS: BASIS SPREAD VS USD GAP ---
# This table shows how the Z-score basis spread translates to actual USD arbitrage gaps.
sigma_usd = 468.03 # 1.0 Z = $468.03

# Calculate mean mismatch for existing events
avg_mismatch_z = df_zoom['mismatch'].mean()
avg_mismatch_usd = avg_mismatch_z * sigma_usd

print(f"Current Avg Basis Spread (Lags < 30 min): {avg_mismatch_z:.4f} Z (${avg_mismatch_usd:.2f})\n")

print("Arbitrage Scalability Table:")
print("-" * 50)
print(f"{'Basis Z':<10} | {'USD Gap':<10} | {'Pip Value':<10}")
print("-" * 50)
for z_val in [0.01, 0.02, 0.03, 0.05, 0.1]:
    usd = z_val * sigma_usd
    pips = usd * 10 # $0.10 = 1 pip
    print(f"{z_val:<10.2f} | ${usd:<9.2f} | {pips:<10.0f} pips")


# In[8]:


# --- CONFIDENCE ANALYSIS: LEAD-LAG RELIABILITY ---
# We bin events by Lag (Time) and Mismatch (Shape Quality) 
# to see where the identifying relationship is most robust.

import seaborn as sns

# Create bins for Lag and Mismatch
df_sep['lag_bin'] = pd.cut(df_sep['lag_minutes'], bins=[-60, -30, -5, 0, 5, 30, 60])
df_sep['mismatch_bin'] = pd.cut(df_sep['mismatch'], bins=[0, 0.05, 0.10, 0.15, 0.20, 0.50])

# Pivot to create heatmap data
pivot_count = df_sep.pivot_table(
    index='mismatch_bin', 
    columns='lag_bin', 
    values='duration', 
    aggfunc='count',
    fill_value=0
)

plt.figure(figsize=(12, 7))
sns.heatmap(pivot_count, annot=True, fmt='d', cmap='YlGnBu', cbar_kws={'label': 'Event Count'})

plt.title("Lead-Lag Reliability Heatmap (Event Frequency)", fontsize=14)
plt.xlabel("Signed Lag (Minutes) | <-- Spot Lead | Futures Lead (Tradeable) -->", fontsize=12)
plt.ylabel("Shape Mismatch (Higher = More Ambiguous)", fontsize=12)

# Highlight the "Prime Zone"
plt.axvspan(1, 3, color='green', alpha=0.1) # Corresponds to negative lag columns roughly
plt.text(1.5, 0.5, "PRIME ARB\nCONFIDENCE", color='darkgreen', fontweight='bold', ha='center', va='center')

plt.tight_layout()
plt.show()

# Print summary of the "Safe Zone"
safe_mask = (df_sep['lag_minutes'] > 0) & (df_sep['mismatch'] < 1.0)
safe_count = len(df_sep[safe_mask])
print(f"High Reliability Events (Lag > 0 AND Mismatch < 1.0): {safe_count} ({safe_count/len(df_sep):.1%} of total)")


# In[9]:


import numpy as np
print("\nMismatch Distribution Diagnostic:")
print("-" * 30)
print(f"Count: {len(df_sep)}")
print(f"Min:   {df_sep['mismatch'].min():.4f}")
print(f"Max:   {df_sep['mismatch'].max():.4f}")
print(f"Mean:  {df_sep['mismatch'].mean():.4f}")
print("\nQuantiles:")
print(df_sep['mismatch'].quantile([0.25, 0.5, 0.75, 0.9, 0.95, 0.99]))

# Check if there are ANY samples > 0.5
high_mismatch = df_sep[df_sep['mismatch'] > 0.5]
print(f"\nSamples with mismatch > 0.5: {len(high_mismatch)}")


# In[10]:


# --- RISK VS REWARD: BASIS SPREAD VS SHAPE MISMATCH ---
# Reward = Basis Spread (How much the price is dislocated)
# Risk = Shape Mismatch (How poorly they match even after alignment)

plt.figure(figsize=(10, 6))
plt.scatter(df_sep["basis_spread"], df_sep["mismatch"], c=df_sep["lag_minutes"].abs(), cmap="plasma", alpha=0.7)
plt.colorbar(label="Absolute Lag (min)")

plt.axvline(0.1, color='red', linestyle='--', alpha=0.5, label="0.1 Z Target")
plt.axhline(0.1, color='green', linestyle='--', alpha=0.5, label="High Confidence Max")

plt.title("Arbitrage Risk Profile: Basis Spread vs Shape Mismatch", fontsize=14)
plt.xlabel("Basis Spread (Z-Score) --> [Potential Profit]", fontsize=12)
plt.ylabel("Shape Mismatch (DTW Dist) --> [Correlation Risk]", fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Quick Summary of the best ones
best_ones = df_sep[(df_sep['basis_spread'] > 0.05) & (df_sep['mismatch'] < 0.08)]
print(f"Prime Opportunities (Basis > 0.05 AND Mismatch < 0.08): {len(best_ones)}")

