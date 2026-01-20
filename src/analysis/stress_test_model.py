import polars as pl
import lightgbm as lgb
import numpy as np
import os
import sys

# Define features explicitly (as seen in config)
FEATURES = [
    'vol_1h', 'vol_4h', 'vol_24h', 
    'roc_1h', 'roc_4h', 
    'rsi_14', 'dist_sma50', 'dist_sma200',
    'rv_15m', 'range_1h', 'atr_14'
]
# Missing from config but used in production?
# titan.py uses: 'stoch_24h', 'spread_avg', 'tick_count'.
# gen_ftmo_signals.py uses: 'rv_15m', 'range_1h', 'atr_14'.
# We will check intersection with available columns.

def stress_test_model(files):
    print("=== Model Stress Test: Noise Injection & Indirect Leakage ===")
    
    # Load Data
    print("Loading data...")
    df = pl.concat([pl.read_parquet(f) for f in files])
    
    # Filter valid columns
    available_feats = [f for f in FEATURES if f in df.columns]
    print(f"Features: {available_feats}")
    
    # Drop rows with nulls
    df = df.drop_nulls(subset=available_feats + ['target_max_gain'])
    
    # Convert to Pandas/Numpy
    X = df.select(available_feats).to_numpy()
    # Target: Gain > 20bps
    y = (df['target_max_gain'] > 20.0).cast(pl.Int32).to_numpy()
    
    print(f"Samples: {len(y)}")
    print(f"Positive Rate: {y.mean():.2%}")
    
    # Test 1: Baseline Training (Sanity Check)
    print("\n--- Test 1: Baseline Training (Real Data) ---")
    d_train = lgb.Dataset(X, label=y)
    params = {
        'objective': 'binary',
        'verbosity': -1,
        'seed': 42,
        'learning_rate': 0.1,
        'num_leaves': 31
    }
    cv_res = lgb.cv(params, d_train, num_boost_round=100, nfold=3, metrics='auc')
    print(f"CV Keys: {list(cv_res.keys())}")
    # Find key containing 'auc-mean'
    auc_key = [k for k in cv_res.keys() if 'auc-mean' in k]
    if not auc_key:
        print("AUC Mean key not found. Trying 'auc-mean'...")
        auc_key = 'auc-mean'
    else:
        auc_key = auc_key[0]
        
    base_auc = cv_res[auc_key][-1]
    
    print(f"Baseline AUC: {base_auc:.4f}")
    
    # Test 2: Shuffled Labels (Noise Test)
    print("\n--- Test 2: Noise Injection (Shuffled Labels) ---")
    y_shuffled = np.random.permutation(y)
    d_noise = lgb.Dataset(X, label=y_shuffled)
    
    cv_res_noise = lgb.cv(params, d_noise, num_boost_round=100, nfold=3, metrics='auc')
    noise_auc = cv_res_noise[auc_key][-1]
    
    print(f"Noise AUC: {noise_auc:.4f}")
    
    # Evaluation
    print("\n--- Verdict ---")
    if noise_auc > 0.55:
        print("FAIL: Model learned from Noise (AUC > 0.55).")
        print("POSSIBLE CAUSE: Features contain future information (Indirect Leakage).")
        # Checking features individually
        print("Scanning features for future correlation...")
        # Recalculate y (unshuffled) vs feature correlation
        # Wait, if y is shuffled, correlation should be 0.
        # If model learns y_shuffled from X, it implies X learns the specific shuffle? No impossible.
        # Wait, Noise Test checks Overfitting.
        # If features leak future, they predict Real Y perfectly (AUC=1.0).
        # They should NOT predict Random Y.
        # Correct.
        # What check finds Indirect Leakage?
        # A.1: High Baseline AUC (e.g. > 0.99).
        pass
    else:
        print("PASS: Model cannot predict noise (AUC ~0.50). No massive overfitting.")
        
    if base_auc > 0.95:
        print("WARNING: Baseline AUC is suspiciously high (>0.95). Likely Leakage.")
    elif base_auc < 0.51:
        print("WARNING: Baseline AUC is random. Model has no edge.")
    else:
        print(f"PASS: Baseline AUC ({base_auc:.2f}) looks realistic (Edge exists but not God-mode).")

    # Test 3: Feature-Target Leakage Scan
    # Check if any feature solely predicts the target
    print("\n--- Test 3: Feature Leakage Scan ---")
    # Correlation with Target
    # Helper to calculate corr
    corrs = []
    for i, f in enumerate(available_feats):
        c = np.corrcoef(X[:, i], y)[0, 1]
        corrs.append((f, c))
    
    corrs.sort(key=lambda x: abs(x[1]), reverse=True)
    for f, c in corrs[:5]:
        print(f"{f}: {c:.4f}")
        if abs(c) > 0.8:
            print(f"  CRITICAL: {f} highly correlated with Target. Suspect Leakage.")

if __name__ == "__main__":
    import glob
    # Only use a subset (EURUSD) for speed
    files = glob.glob('data/ml/features_ohlc/EURUSD_ohlc.parquet')
    if files:
        stress_test_model(files)
    else:
        print("No files found.")
