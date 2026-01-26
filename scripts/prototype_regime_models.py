
import os
import sys
import polars as pl
import pandas as pd
import lightgbm as lgb
from datetime import datetime
import numpy as np
from sklearn.metrics import roc_auc_score, precision_score

# Add project root to sys.path
sys.path.append(os.getcwd())
from src.forge.train import TitanTrainer

def get_regime_mask(df_pd, regime_name):
    # Regimes defined in REGIME_SPECIFICATION.md
    
    # Regime 1: High Velocity (Aggressive Trend)
    # < 3.3 / < 2.5
    if regime_name == "High Velocity":
        return (df_pd['avg_dur_5bps'] < 3.3) & (df_pd['avg_dur_3bps'] < 2.5)
        
    # Regime 2: Mean Reversion (The Fade)
    # 3.3 - 4.3 / 2.0 - 2.5
    elif regime_name == "Mean Reversion":
        return (df_pd['avg_dur_5bps'] >= 3.3) & (df_pd['avg_dur_5bps'] <= 4.3) & \
               (df_pd['avg_dur_3bps'] >= 2.0) & (df_pd['avg_dur_3bps'] <= 2.5)
               
    # Regime 3: Slow Diffusion (Micro-Scalp)
    # 5.4 - 6.9 / 3.0 - 3.9
    # Using broader bucket proxy for simplicity if needed, but sticking to spec
    elif regime_name == "Slow Diffusion":
        return (df_pd['avg_dur_5bps'] >= 5.4) & (df_pd['avg_dur_5bps'] <= 7.0) & \
               (df_pd['avg_dur_3bps'] >= 3.0) & (df_pd['avg_dur_3bps'] <= 3.9)
               
    # Regime 4: Sticky Chop (No-Trade)
    # > 7.0 / > 4.0
    elif regime_name == "Sticky Chop":
        return (df_pd['avg_dur_5bps'] > 7.0) | (df_pd['avg_dur_3bps'] > 4.0)
        
    return pd.Series([False]*len(df_pd), index=df_pd.index)

def run_prototype():
    print("=== REGIME MODEL PROTOTYPING ===")
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Split Train/Test (Time-based to avoid leakage)
    cut_off = datetime(2024, 6, 1).replace(tzinfo=None) # Last 1.5 years as test
    
    pdf = df.to_pandas()
    # Ensure UTC naive for comparison if needed, or just convert col
    pdf['timestamp'] = pd.to_datetime(pdf['timestamp']).dt.tz_localize(None)
    
    train_mask = pdf['timestamp'] < cut_off
    test_mask = pdf['timestamp'] >= cut_off
    
    # Features to use (Standard set)
    features = [c for c in trainer.feature_cols if c in pdf.columns]
    
    # Targets to test per regime
    regime_tests = {
        "High Velocity": ["25_10", "20", "10", "5"], # Added 5bps and 25_10
        "Mean Reversion": ["10", "5"],
        "Slow Diffusion": ["5", "10"],
    }
    
    results = []
    
    params = {
        'objective': 'multiclass',
        'num_class': 3,
        'verbosity': -1,
        'boosting_type': 'gbdt',
        'n_jobs': -1,
        'seed': 42,
        'learning_rate': 0.05,
        'num_leaves': 31,
    }
    
    for regime, targets in regime_tests.items():
        print(f"\n--- Prototyping Regime: {regime} ---")
        
        # Get Regime Data
        r_mask = get_regime_mask(pdf, regime)
        
        r_train = pdf[r_mask & train_mask]
        r_test = pdf[r_mask & test_mask]
        
        print(f"  Train samples: {len(r_train):,}")
        print(f"  Test samples:  {len(r_test):,}")
        
        if len(r_train) < 1000:
            print("  Skipping (Insufficent Data)")
            continue
            
        for t_sfx in targets:
            target_col = f"buy_label_{t_sfx}"
            if target_col not in pdf.columns:
                target_col = f"buy_label_{t_sfx}_{t_sfx}" # Handle shorthand 20 -> 20_20 confusion if any
                if target_col not in pdf.columns:
                     # Fallback to pure suffix check
                     print(f"  Target {t_sfx} not found, skipping")
                     continue
            
            print(f"  Training for Target: {target_col}...")
            
            # Prepare training data
            y_train = r_train[target_col].astype(int)
            y_test = r_test[target_col].astype(int)
            
            # Filter NaNs
            valid_train = y_train.notnull()
            X_curr_train = r_train.loc[valid_train, features]
            y_curr_train = y_train[valid_train]
            
            valid_test = y_test.notnull()
            X_curr_test = r_test.loc[valid_test, features]
            y_curr_test = y_test[valid_test]
            
            # Train
            clf = lgb.LGBMClassifier(**params)
            clf.fit(X_curr_train, y_curr_train)
            
            # Predict
            probs = clf.predict_proba(X_curr_test)
            preds = np.argmax(probs, axis=1) # 0=Loss, 1=Win, 2=Time
            
            # Metrics - Threshold Sweep
            thresholds = [0.50, 0.51, 0.52, 0.54, 0.56, 0.58, 0.60]
            win_probs = probs[:, 1]
            try:
                auc = roc_auc_score((y_curr_test == 1).astype(int), win_probs)
            except:
                auc = 0.5
            
            for th in thresholds:
                high_conf_idx = np.where(win_probs > th)[0]
                n_trades = len(high_conf_idx)
                
                precision = 0.0
                if n_trades > 0:
                    y_high_conf = y_curr_test.iloc[high_conf_idx]
                    n_wins = sum(y_high_conf == 1)
                    precision = n_wins / n_trades
                
                # Baseline Win Rate (Class 1 / All) in test set
                base_wr = sum(y_curr_test == 1) / len(y_curr_test)
                
                print(f"    [Th={th:.2f}] Prec: {precision:.1%} | Trades: {n_trades}")
                
                results.append({
                    "Regime": regime,
                    "Target": t_sfx,
                    "Threshold": th,
                    "Test_AUC": auc,
                    "Precision": precision,
                    "Trades": n_trades,
                    "Base_WR": base_wr
                })
            
    print("\n=== PROTOTYPE RESULTS SUMMARY ===")
    res_df = pd.DataFrame(results)
    print(res_df.to_string(index=False))
    res_df.to_csv("models/regime_prototype_results.csv", index=False)

if __name__ == "__main__":
    run_prototype()
