
import numpy as np
import dtw

# Synthetic Data
# Scenario: Futures (Reference) Leads Spot (Query)
# Futures moves at t=2
# Spot moves at t=5 (Lag = 3)

futures = np.array([0, 0, 1, 1, 1, 1, 1, 1, 1, 1]) # Step at idx 2
spot    = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1]) # Step at idx 5

# DTW: dtw(query, reference) => dtw(spot, futures)
# We align Spot TO Futures.
alignment = dtw.dtw(spot, futures, keep_internals=True)

# Indices
idx_spot = alignment.index1
idx_fut = alignment.index2

diff = idx_fut - idx_spot
mean_lag = np.mean(diff)

print(f"Futures Step Index: 2")
print(f"Spot Step Index: 5")
print(f"True Lag: Spot is 3 steps BEHIND Futures.")
print(f" Calculated Mean Diff (FutIdx - SpotIdx): {mean_lag}")

if mean_lag < 0:
    print("CONCLUSION: Negative Diff => Futures Leads (Reference Leads Query)")
elif mean_lag > 0:
    print("CONCLUSION: Positive Diff => Spot Leads (Query Leads Reference)")
else:
    print("CONCLUSION: Zero Lag")
