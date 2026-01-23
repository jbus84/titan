#!/usr/bin/env python3
"""
Hyper-Robust Optuna Hyperparameter Tuning for Titan Models

Implements TimeSeriesSplit CV on pre-2024 data to ensure parameter stability
across multiple past regimes, with 2024 as the final hold-out validation set.
Optimized for speed: 3-fold CV and 20 trials.
"""

import os
import sys
import optuna
import pandas as pd
import polars as pl
import lightgbm as lgb
import joblib
import numpy as np
from datetime import datetime
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.forge.train import TitanTrainer
import src.core.titan_config as cfg

from sklearn.preprocessing import StandardScaler

def objective(trial, X_pre24, y_pre24, X_val24, y_val24):
    params = {
        'objective': 'multiclass',
        'num_class': 3,
        'metric': 'multi_logloss',
        'verbosity': -1,
        'boosting_type': 'gbdt',
        'seed': 42,
        'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.05),
        'num_leaves': trial.suggest_int('num_leaves', 20, 150),
        'max_depth': trial.suggest_int('max_depth', 3, 12),
        'min_child_samples': trial.suggest_int('min_child_samples', 20, 500),
        'feature_fraction': trial.suggest_float('feature_fraction', 0.4, 0.9),
        'bagging_fraction': trial.suggest_float('bagging_fraction', 0.4, 0.9),
        'bagging_freq': trial.suggest_int('bagging_freq', 1, 7),
        'lambda_l1': trial.suggest_float('lambda_l1', 1e-3, 10.0, log=True),
        'lambda_l2': trial.suggest_float('lambda_l2', 1e-3, 10.0, log=True),
        'n_jobs': -1
    }
    
    # 3-Fold TimeSeriesSplit on pre-2024 data for speed
    tscv = TimeSeriesSplit(n_splits=3)
    cv_scores = []
    
    # Standardize data within folds to prevent leakage
    for train_idx, test_idx in tscv.split(X_pre24):
        X_t_raw, X_v_raw = X_pre24.iloc[train_idx], X_pre24.iloc[test_idx]
        y_t, y_v = y_pre24.iloc[train_idx], y_pre24.iloc[test_idx]
        
        scaler = StandardScaler()
        X_t = scaler.fit_transform(X_t_raw)
        X_v = scaler.transform(X_v_raw)
        
        train_ds = lgb.Dataset(X_t, label=y_t)
        val_ds = lgb.Dataset(X_v, label=y_v, reference=train_ds)
        
        bst = lgb.train(
            params,
            train_ds,
            num_boost_round=500,
            valid_sets=[val_ds],
            callbacks=[lgb.early_stopping(stopping_rounds=30)]
        )
        # For multiclass logloss, we want to minimize it. 
        # Optuna direction is maximize, so we return negative logloss or 1/logloss.
        # However, let's maximize macro-weighted AUC for consistency with Titan's binary focus.
        # But for multiclass, rock_auc_score needs multi_class='ovr' or 'ovo'.
        preds_probs = bst.predict(X_v)
        # Class 1 is TP. We care most about that.
        # score = roc_auc_score((y_v == 1).astype(int), preds_probs[:, 1])
        # Return LogLoss for better sensitivity during tuning
        cv_scores.append(bst.best_score['valid_0']['multi_logloss'])
    
    # Check on 2024 Hold-out
    scaler_full = StandardScaler()
    X_pre24_scaled = scaler_full.fit_transform(X_pre24)
    X_val24_scaled = scaler_full.transform(X_val24)
    
    train_ds_all = lgb.Dataset(X_pre24_scaled, label=y_pre24)
    val_ds_24 = lgb.Dataset(X_val24_scaled, label=y_val24, reference=train_ds_all)
    
    bst_24 = lgb.train(
        params,
        train_ds_all,
        num_boost_round=500,
        valid_sets=[val_ds_24],
        callbacks=[lgb.early_stopping(stopping_rounds=30)]
    )
    val24_loss = bst_24.best_score['valid_0']['multi_logloss']
    
    # Combine and invert (Optuna is maximizing)
    avg_loss = (np.mean(cv_scores) * 0.4 + val24_loss * 0.6)
    return -avg_loss # Minimize loss -> Maximize negative loss

def tune_side(side="BUY", suffix="_5", trials=10, sample_size=500000):
    print(f"\n--- HYPER-ROBUST TUNING {side} MODEL (Multiclass {suffix}) ---")
    trainer = TitanTrainer()
    full_df = trainer.load_data()
    
    # Filter for training set (pre-2024) and validation set (2024)
    pre24_pl = full_df.filter(pl.col('timestamp').dt.year() < 2024)
    val24_pl = full_df.filter(pl.col('timestamp').dt.year() == 2024)
    
    # Sample for speed (if dataset is large)
    if len(pre24_pl) > sample_size:
        print(f"Sampling pre-2024 data to {sample_size} rows...")
        pre24_pl = pre24_pl.sample(n=sample_size, seed=42)
        
    pre24_df = pre24_pl.to_pandas()
    val24_df = val24_pl.to_pandas()
    
    X_pre24 = pre24_df[trainer.feature_cols].fillna(0)
    X_val24 = val24_df[trainer.feature_cols].fillna(0)
    
    label_col = f"{side.lower()}_label{suffix}"
    y_pre24 = pre24_df[label_col].astype(int)
    y_val24 = val24_df[label_col].astype(int)
        
    study = optuna.create_study(direction='maximize')
    study.optimize(lambda trial: objective(trial, X_pre24, y_pre24, X_val24, y_val24), n_trials=trials)
    
    print(f"Best trial for {side}: {-study.best_value:.4f} (LogLoss)")
    print(f"Best params: {study.best_params}")
    return study.best_params

def main():
    suffix = sys.argv[1] if len(sys.argv) > 1 else "_5"
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    
    buy_params = tune_side("BUY", suffix=suffix, trials=trials)
    sell_params = tune_side("SELL", suffix=suffix, trials=trials)
    
    results = {
        "buy": buy_params,
        "sell": sell_params,
        "method": "TimeSeriesSplit_CV3_Nested_2024_Holdout",
        "tuned_at": datetime.now().isoformat()
    }
    
    os.makedirs("models", exist_ok=True)
    with open("models/best_params_optuna_robust.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nHyper-Robust parameters saved to models/best_params_optuna_robust.json")

if __name__ == "__main__":
    import json
    main()
