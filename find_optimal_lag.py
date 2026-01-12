import polars as pl
import numpy as np

# Load data
try:
    df = pl.read_parquet("eda/aligned_data.parquet")
    print(f"Loaded {len(df)} rows.")
except Exception as e:
    print(f"Error loading: {e}")
    exit(1)

# Calculate returns again just to be sure
df = df.with_columns([
    (pl.col("spot_close").log().diff().fill_null(0)).alias("s_ret"),
    (pl.col("futures_close").log().diff().fill_null(0)).alias("f_ret")
])

s_ret = df["s_ret"].to_numpy()
f_ret = df["f_ret"].to_numpy()

# We need to handle potential NaNs (inf)
s_ret = np.nan_to_num(s_ret)
f_ret = np.nan_to_num(f_ret)

# Cross Correlation
# Since we suspect a large offset (hours), we can't use full convolution on 300k points easily without FFT.
# scipy.signal.correlate with FFT is fast.

from scipy.signal import correlate

print("Computing Cross-Correlation (FFT)...")
# Normalize
s_ret = (s_ret - np.mean(s_ret)) / (np.std(s_ret) + 1e-9)
f_ret = (f_ret - np.mean(f_ret)) / (np.std(f_ret) + 1e-9)

# Correlate
# mode='full' returns size N+N-1
xcorr = correlate(s_ret, f_ret, method='fft')
lags = np.arange(-len(s_ret) + 1, len(s_ret))

# Find Peak
# We search within +/- 12 hours = +/- 720 minutes
max_lag_min = 720 
center_idx = len(s_ret) - 1

# Limit search window
valid_indices = slice(center_idx - max_lag_min, center_idx + max_lag_min + 1)
window_lags = lags[valid_indices]
window_corr = xcorr[valid_indices] / len(s_ret) # Normalize by N for approx correlation coeff

best_idx = np.argmax(np.abs(window_corr))
best_lag = window_lags[best_idx]
best_corr = window_corr[best_idx]

print(f"\n--- Results ---")
print(f"Peak Correlation: {best_corr:.4f}")
print(f"Optimal Lag: {best_lag} minutes")

if best_lag > 0:
    print(f"Interpretation: Futures is AHEAD of Spot by {best_lag} minutes (or Spot is delayed).")
    print("Alignment Fix: Shift Futures BACK (subtract time) or Shift Spot FORWARD.")
elif best_lag < 0:
    print(f"Interpretation: Futures is BEHIND Spot by {abs(best_lag)} minutes.")
    print("Alignment Fix: Shift Futures FORWARD (add time).")
else:
    print("Interpretation: Lag is 0. Aligned (but correlation is low?)")

# Check if there's a secondary peak (e.g. 5 hours = 300 min)
print("\nChecking specific hourly offsets:")
for hr in [-5, -4, 0, 4, 5]:
    lag_m = hr * 60
    idx = center_idx + lag_m
    if 0 <= idx < len(xcorr):
        corr_val = xcorr[idx] / len(s_ret)
        print(f"Lag {hr}h ({lag_m}m): {corr_val:.4f}")
