
import numpy as np
import pandas as pd
import dtw
from collections import deque
from .config import WINDOW_SIZE, Z_SCORE_THRESHOLD

class SignalEngine:
    def __init__(self, window_size=WINDOW_SIZE):
        self.window_size = window_size
        self.spot_buffer = deque(maxlen=window_size)
        self.fut_buffer = deque(maxlen=window_size)
        self.timestamps = deque(maxlen=window_size)
        
    def update(self, timestamp, spot_price, fut_price):
        """
        Ingest new 1-minute bar and return Signal if applicable.
        """
        self.timestamps.append(timestamp)
        self.spot_buffer.append(spot_price)
        self.fut_buffer.append(fut_price)
        
        if len(self.spot_buffer) < self.window_size:
            return None # Warming up
            
        return self._compute_signal()
        
    def _compute_signal(self):
        # 1. Convert to Numpy
        s = np.array(self.spot_buffer)
        f = np.array(self.fut_buffer)
        
        # 2. Local Z-Score (Critical for avoiding lookahead)
        s_mean = np.mean(s)
        s_std = np.std(s) + 1e-9
        s_z = (s - s_mean) / s_std
        
        f_mean = np.mean(f)
        f_std = np.std(f) + 1e-9
        f_z = (f - f_mean) / f_std
        
        # 3. Compute DTW
        try:
            alignment = dtw.dtw(f_z, s_z, keep_internals=True)
            dist = alignment.distance
            
            # Normalize Distance (Z-Score of distance itself is hard in live streaming 
            # without a long history of distances. We use a raw threshold or running stats.)
            # For this V1, we use a calibrated raw distance threshold equivalent to Z=0.5.
            # Based on our analysis, mean raw dist was ~X. 
            # We'll use a simplified check: High Mismatch is Bad, Low Mismatch + High Lag is Good.
            # ACTUALLY: The notebook used Z-Scored Distance. 
            # To replicate "Regime B", we need a rolling mean/std of the DTW distance itself.
            # We will return the raw metrics for the Bot logic to handle stateful Z-scoring if needed.
            
            # 4. Lag Calculation
            # Positive Lag => Futures Lead
            lag = (alignment.index2.mean() - alignment.index1.mean())
            
            # 5. Direction
            # If Futures Lead (Lag > 0), check spread
            # F_z > S_z => Long
            spread = f_z[-1] - s_z[-1] # Check most recent? Or average?
            # Analysis used f_z[0] - s_z[0] (Start of window).
            # Live, "Start of Window" is 15 mins ago. 
            # We want to know if Futures ARE LEADING NOW.
            # Actually, "Futures Indices are Lower" means "Spot matches Past Futures".
            # So Futures are AHEAD.
            
            # Signal Direction:
            # If F > S (normalized), Spot should catch up UP.
            
            signal_type = "NEUTRAL"
            if lag > 0.5: # Sufficient valid lag
                if spread > 0.1: # Futures significantly above Spot
                    signal_type = "LONG"
                elif spread < -0.1:
                    signal_type = "SHORT"
            
            return {
                "timestamp": self.timestamps[-1],
                "dtw_dist": dist,
                "lag": lag,
                "spread_z": spread,
                "signal": signal_type,
                "spot_price": s[-1],
                "fut_price": f[-1]
            }
            
        except Exception as e:
            print(f"DTW Error: {e}")
            return None
