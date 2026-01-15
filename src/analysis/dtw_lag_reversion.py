import pandas as pd
import numpy as np

import argparse

def analyze_reversion():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, default='data/dtw_regime_scan.csv')
    args = parser.parse_args()

    print(f"Loading Scan Results from {args.input}...")
    df = pd.read_csv(args.input)
    lag = df['avg_lag'].values
    
    print("=== Lag Reversion Analysis ===")
    print(f"Count: {len(lag)}")
    print(f"AR(1) Autocorrelation: {pd.Series(lag).autocorr(lag=1):.4f}")
    
    # Check conditional reversion
    threshold = 5.0
    
    # Futures Leading Extremes
    high_lag = df[df['avg_lag'] > threshold]
    next_indices = high_lag.index + 1
    valid_next = next_indices[next_indices < len(df)]
    next_vals = df.iloc[valid_next]['avg_lag'].values
    current_vals = df.iloc[valid_next - 1]['avg_lag'].values
    
    reverted = np.sum(next_vals < current_vals)
    prob_revert = reverted / len(valid_next) if len(valid_next) > 0 else 0
    print(f"\nCondition: Lag > {threshold} min (Futures extremey ahead)")
    print(f"Count: {len(high_lag)}")
    print(f"Prob(Next Lag < Current Lag): {prob_revert:.2%}")
    print(f"Avg Change: {np.mean(next_vals - current_vals):.4f} min")
    
    # Spot Leading Extremes
    low_lag = df[df['avg_lag'] < -threshold]
    next_indices_l = low_lag.index + 1
    valid_next_l = next_indices_l[next_indices_l < len(df)]
    next_vals_l = df.iloc[valid_next_l]['avg_lag'].values
    current_vals_l = df.iloc[valid_next_l - 1]['avg_lag'].values
    
    reverted_l = np.sum(next_vals_l > current_vals_l)
    prob_revert_l = reverted_l / len(valid_next_l) if len(valid_next_l) > 0 else 0
    print(f"\nCondition: Lag < -{threshold} min (Spot extremey ahead)")
    print(f"Count: {len(low_lag)}")
    print(f"Prob(Next Lag > Current Lag): {prob_revert_l:.2%}")
    print(f"Avg Change: {np.mean(next_vals_l - current_vals_l):.4f} min")
    
    # Ornstein-Uhlenbeck Half Life
    # dX = -theta * (X - mu) dt + sigma dW
    # Discrete: X(t) = c + phi * X(t-1) + eps
    # theta = -ln(phi) / dt
    # half_life = ln(2) / theta
    
    # Regress Lag(t) on Lag(t-1)
    lag_t = lag[1:]
    lag_tm1 = lag[:-1]
    
    # model = sm.OLS(lag_t, sm.add_constant(lag_tm1))
    # res = model.fit()
    # phi = res.params[1]
    
    # Numpy Polyfit (deg 1)
    # y = m*x + c
    slope, intercept = np.polyfit(lag_tm1, lag_t, 1)
    phi = slope
    
    print(f"\nPhi (AR1): {phi:.4f}")
    
    if phi < 1:
        # Assuming dt = 30 mins (stride)
        dt = 30 
        theta = -np.log(phi) / dt
        half_life_min = np.log(2) / theta
        print(f"Half-Life of Reversion: {half_life_min:.2f} minutes")
    else:
        print("Lag is Non-Stationary (Phi >= 1)!")

if __name__ == "__main__":
    analyze_reversion()
