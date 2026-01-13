
import numpy as np
from dtw import dtw
import matplotlib.pyplot as plt

def test_signed_lag_direction():
    print("--- Verifying Signed Lag Direction ---")
    
    # Generate Synthetic Data
    # Spot leads Futures (Futures is lagging)
    # Spot(t) happens at t. Fut(t) happens at t + lag. 
    # Fut is shifted RIGHT.
    t = np.linspace(0, 20, 100)
    spot = np.sin(t)
    
    # Futures lags by 10 indices
    lag_indices = 10
    # Futures is shifted RIGHT (starts later)
    futures_lagging = np.roll(spot, shift=lag_indices)
    # Fix the wrap-around artifact for clarity (flatline the start)
    futures_lagging[:lag_indices] = 0 
    
    # Spot Lags Futures (Futures leads)
    # Spot is shifted RIGHT.
    spot_lagging = np.roll(spot, shift=lag_indices)
    spot_lagging[:lag_indices] = 0
    futures_leading = spot
    
    # 1. Test Spot Leads (Futures Lagging)
    print("\nCase 1: Spot Leads (Futures Lagging by ~10 indices)")
    # We expect Spot to be "ahead". 
    # Spot[k] matches Fut[k + 10].
    # idx_spot = k, idx_fut = k + 10.
    # diff = k - (k+10) = -10.
    # Notebook comment: "Signed Lag > 0 (Minutes): Spot Leads."
    # My manual Calc: negative.
    
    alignment = dtw(spot[20:80], futures_lagging[20:80], keep_internals=True)
    idx_spot = alignment.index1
    idx_fut = alignment.index2
    diff = np.mean(idx_spot - idx_fut)
    print(f"Calculated Signed Lag (idx_spot - idx_fut): {diff:.4f}")
    
    
    # 2. Test Futures Leads (Spot Lagging)
    print("\nCase 2: Futures Leads (Spot Lagging by ~10 indices) -> TRADEABLE SCENARIO")
    # We expect Spot to be "behind". 
    # Spot[k+10] matches Fut[k]. 
    # idx_spot = k+10, idx_fut = k.
    # diff = (k+10) - k = +10.
    # Notebook comment: "Signed Lag < 0 (Minutes): Futures Lead"
    # My manual Calc: positive.
    
    alignment2 = dtw(spot_lagging[20:80], futures_leading[20:80], keep_internals=True)
    idx_spot2 = alignment2.index1
    idx_fut2 = alignment2.index2
    diff2 = np.mean(idx_spot2 - idx_fut2)
    print(f"Calculated Signed Lag (idx_spot - idx_fut): {diff2:.4f}")

    # Conclusion
    print("\n--- Conclusion ---")
    if diff2 > 0:
        print("EMPIRICAL: When Futures Lead (Spot Lags), Signed Lag is POSITIVE.")
    else:
        print("EMPIRICAL: When Futures Lead (Spot Lags), Signed Lag is NEGATIVE.")
        
if __name__ == "__main__":
    try:
        test_signed_lag_direction()
    except Exception as e:
        print(f"Error running test: {e}")
