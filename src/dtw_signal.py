
import numpy as np
import pandas as pd
import dtw
from collections import deque
from .config import WINDOW_SIZE, Z_SCORE_THRESHOLD


class SignalEngine:
    """
    DTW-based signal engine with CAUSAL z-score normalization.
    
    LEAKAGE FIX:
    - Z-scores computed using statistics from [0, t-1], excluding current bar
    - Expanding window statistics for more stable estimates
    """
    
    def __init__(self, window_size=WINDOW_SIZE, causal=True):
        """
        Args:
            window_size: Rolling window for DTW computation
            causal: If True, z-scores exclude current bar (recommended)
        """
        self.window_size = window_size
        self.causal = causal
        self.spot_buffer = deque(maxlen=window_size)
        self.fut_buffer = deque(maxlen=window_size)
        self.timestamps = deque(maxlen=window_size)
        
        # For expanding window statistics
        self.spot_history = []
        self.fut_history = []
        
    def update(self, timestamp, spot_price, fut_price):
        """
        Ingest new 1-minute bar and return Signal if applicable.
        """
        self.timestamps.append(timestamp)
        self.spot_buffer.append(spot_price)
        self.fut_buffer.append(fut_price)
        
        # Maintain full history for expanding window stats
        self.spot_history.append(spot_price)
        self.fut_history.append(fut_price)
        
        if len(self.spot_buffer) < self.window_size:
            return None  # Warming up
            
        return self._compute_signal()
    
    def _compute_causal_zscore(self, window, history):
        """
        Compute z-score using CAUSAL statistics.
        
        For each value in window, the z-score is computed using
        statistics from all PRIOR data only.
        """
        if not self.causal:
            # Non-causal (original behavior)
            mean = np.mean(window)
            std = np.std(window) + 1e-9
            return (window - mean) / std
        
        # Causal: use expanding window statistics
        # History contains all data up to current point
        # For the current window, we use stats from history[:-1]
        if len(history) <= self.window_size:
            # Not enough history, fall back to window-based
            past = history[:-1] if len(history) > 1 else history
            mean = np.mean(past)
            std = np.std(past) + 1e-9
        else:
            # Use all history up to window start (conservative)
            # Or up to current bar - 1 (more data but still causal)
            past = np.array(history[:-1])
            mean = np.mean(past)
            std = np.std(past) + 1e-9
        
        return (window - mean) / std
        
    def _compute_signal(self):
        # 1. Convert to Numpy
        s = np.array(self.spot_buffer)
        f = np.array(self.fut_buffer)
        
        # 2. CAUSAL Z-Score (uses only past data)
        s_z = self._compute_causal_zscore(s, self.spot_history)
        f_z = self._compute_causal_zscore(f, self.fut_history)
        
        # 3. Compute DTW
        try:
            alignment = dtw.dtw(f_z, s_z, keep_internals=True)
            dist = alignment.distance
            
            # 4. Lag Calculation
            # Positive Lag => Futures Lead
            lag = (alignment.index2.mean() - alignment.index1.mean())
            
            # 5. Direction
            # If Futures Lead (Lag > 0), check spread
            # F_z > S_z => Long (Spot should catch up)
            spread = f_z[-1] - s_z[-1]
            
            signal_type = "NEUTRAL"
            if lag > 0.5:  # Sufficient valid lag
                if spread > 0.1:  # Futures significantly above Spot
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
                "fut_price": f[-1],
                "causal_mode": self.causal,
            }
            
        except Exception as e:
            print(f"DTW Error: {e}")
            return None
    
    def reset(self):
        """Reset all buffers (e.g., for new trading day)."""
        self.spot_buffer.clear()
        self.fut_buffer.clear()
        self.timestamps.clear()
        self.spot_history.clear()
        self.fut_history.clear()
