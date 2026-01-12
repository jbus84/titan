
import polars as pl
import numpy as np
import dtw
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load Data
DATA_PATH = "eda/aligned_data_regimes.parquet"
try:
    df = pl.read_parquet(DATA_PATH)
except:
    print("Data not found.")
    exit(1)

# Sort and Extract Events
df = df.sort("timestamp")
spot_z = df["spot_z"].to_numpy()
fut_z = df["futures_z"].to_numpy()
timestamps = df["timestamp"].to_numpy()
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

# 2. Analyze Lead/Lag for EACH Event
results = []

print("Running DTW on individual events...")

for i, ev in enumerate(events):
    start_idx = ev[0]
    end_idx = ev[-1]
    
    # Add a small buffer to context if needed, but strict event window is fine for checking internal dynamics
    # We want to know: WITHIN this dislocation, who moved first?
    s_seg = spot_z[start_idx : end_idx+1]
    f_seg = fut_z[start_idx : end_idx+1]
    
    # Skip tiny events
    if len(s_seg) < 10:
        continue
        
    try:
        # Compute Warping Path
        alignment = dtw.dtw(s_seg, f_seg, keep_internals=True)
        
        # Deviation: Index2 (Futures) - Index1 (Spot)
        # Positive => Spot matches Future Futures => Futures is Ahead (Index1 < Index2)
        # Example: Spot[10] matches Fut[15]. Fut was at that price 5 steps ago? No.
        # Wait. 
        # Path aligns S[i] with F[j].
        # If j > i (Path above diagonal):
        # S[10] matches F[15]. 
        # This implies F reached that structural point at index 15, while S reached it at index 10.
        # This would mean S is AHEAD (S reached it earlier).
        # Let's re-verify the interpretation standard.
        #
        # Standard: i=Query(Spot), j=Reference(Futures).
        # Warping: w_k = (i_k, j_k).
        # If j_k > i_k: 
        # Spot index (time) < Futures index (time).
        # Spot is "older" time matching Futures "newer" time? 
        # NO. The indices are timestamps.
        # S[t] matches F[t+lag].
        # If S[t] ~= F[t+5]. 
        # Price at Time T (Spot) looks like Price at Time T+5 (Futures).
        # This means Spot PREDICTED Futures? (Spot Lead).
        
        # Let's look at the Lag Plotting usually.
        # If curve is ABOVE diagonal (j > i):
        # j (Futures Axis, Y) is larger than i (Spot Axis, X).
        # To match Spot at time T, we need Futures at time T+Lag.
        # S(t) ~ F(t+5).
        # This implies Spot is leading Futures.
        
        # WAIT. Earlier global analysis said:
        # "Positive Deviation => Path primarily ABOVE diagonal => Futures Lead"
        # I need to be 100% sure of this interpretation.
        # Let's consider a simple lag: F(t) = S(t-5). (Spot Leads, Futures Lags).
        # S = [0, 1, 2, 3, 4, 5]
        # F = [0, 0, 0, 0, 0, 1] (Delayed)
        # Align S[1] (val 1) with F[5] (val 1).
        # i=1, j=5.
        # j > i. 
        # Path is ABOVE diagonal.
        # Scenario: F(t) = S(t-lag). Futures is LAGGING.
        # Result: Path ABOVE diagonal.
        #
        # So: Above Diagonal (j > i) => Futures Lagging (Spot Leading).
        #
        # Let's check the reverse: F(t) = S(t+5). (Futures Leads).
        # S = [0, 0, 0, 0, 0, 1]
        # F = [0, 1, 2, 3, 4, 5]
        # Align S[5] (val 1) with F[1] (val 1).
        # i=5, j=1.
        # j < i.
        # Path is BELOW diagonal.
        #
        # So: Below Diagonal (j < i) => Futures Leading.
        
        # CRITICAL RE-EVALUATION:
        # My previous script output: "Positive Deviation (122) => Futures Lead".
        # Let's check the code: `diff = res.index2 - res.index1`.
        # If diff > 0, then index2 (j) > index1 (i). 
        # Above diagonal.
        # Based on my derivation just now: Above Diagonal => Futures Lagging (Spot Leading).
        
        # This contradicts my previous "Futures Lead" conclusion in the walkthrough.
        # If Spot Leading is the standard microstructure findings (Regime A), maybe Regime B is just "More Spot Lead"?
        # OR, did I swap X and Y?
        # dtw(x, y). x=Spot, y=Futures.
        # Correct.
        
        # Let's empirically check in this script with a synthetic test first.
        
        # Calculate deviation
        diff = alignment.index2 - alignment.index1
        mean_lag = np.mean(diff)
        
        results.append({
            "mid_time": timestamps[(start_idx + end_idx)//2],
            "mean_lag": mean_lag, 
            "abs_lag": abs(mean_lag)
        })
        
    except Exception as e:
        print(f"DTW Failed for event {i}: {e}")

# 3. Synthetic Verification
# Create synthetic Lead/Lag to confirm sign
t = np.linspace(0, 10, 100)
x = np.sin(t) # Spot
y_lag = np.sin(t - 1) # Futures Lags Spot (Shifted Right)
y_lead = np.sin(t + 1) # Futures Leads Spot (Shifted Left)

try:
    # Case A: Futures Lags (Spot Lead)
    # y matches x from earlier. x(t) ~ y(t+1).
    align_lag = dtw.dtw(x, y_lag, keep_internals=True)
    lag_diff = np.mean(align_lag.index2 - align_lag.index1)
    
    # Case B: Futures Leads
    # y matches x from future. x(t) ~ y(t-1).
    align_lead = dtw.dtw(x, y_lead, keep_internals=True)
    lead_diff = np.mean(align_lead.index2 - align_lead.index1)
    
    print("\n--- Calibration (Synthetic) ---")
    print(f"Case A (Futures LAGS / Spot Leads): Mean Diff = {lag_diff:.2f}")
    print(f"Case B (Futures LEADS): Mean Diff = {lead_diff:.2f}")
    
    # Interpretation Logic
    if lag_diff > 0:
        print("Calibrated: Positive Diff (+) means Futures LAGS (Spot Leads).")
        POSITIVE_MEAN_SPOT_LEAD = True
    else:
        print("Calibrated: Positive Diff (+) means Futures LEADS.")
        POSITIVE_MEAN_SPOT_LEAD = False
        
except:
    print("Calibration failed.")
    POSITIVE_MEAN_SPOT_LEAD = True # Fallback assumption? No, strictly rely on output.

# 4. Summarize Real Data
if results:
    df_res = pd.DataFrame(results)
    
    print("\n--- Regime B Lead/Lag Consistency ---")
    
    # Apply Calibration
    if POSITIVE_MEAN_SPOT_LEAD:
        # + means Spot Lead, - means Futures Lead
        df_res["Leader"] = df_res["mean_lag"].apply(lambda x: "Spot" if x > 0 else "Futures")
    else:
        # + means Futures Lead, - means Spot Lead
        df_res["Leader"] = df_res["mean_lag"].apply(lambda x: "Futures" if x > 0 else "Spot")

    counts = df_res["Leader"].value_counts()
    print(counts)
    
    total = len(df_res)
    fut_lead_count = counts.get("Futures", 0)
    spot_lead_count = counts.get("Spot", 0)
    
    print(f"\nConsistency Stats:")
    print(f"Futures Lead: {fut_lead_count}/{total} ({fut_lead_count/total*100:.1f}%)")
    print(f"Spot Lead:   {spot_lead_count}/{total} ({spot_lead_count/total*100:.1f}%)")
    
    # Magnitude
    avg_mag = df_res["abs_lag"].mean()
    print(f"Average Lag Magnitude: {avg_mag:.2f} indices")
    
else:
    print("No valid events analyzed.")
