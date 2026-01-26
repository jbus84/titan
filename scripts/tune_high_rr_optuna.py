
import os
import sys
import optuna
import pandas as pd
import polars as pl
import lightgbm as lgb
import numpy as np
from datetime import datetime, timezone
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score

# Add project root to sys.path
sys.path.append(os.getcwd())
from src.forge.train import TitanTrainer
import src.core.titan_config as cfg

def objective(trial, X, y):
    # Search Space - Model Parameters
    params = {
        'objective': 'multiclass',
        'num_class': 3,
        'metric': 'multi_logloss',
        'verbosity': -1,
        'boosting_type': 'gbdt',
        'n_jobs': -1,
        'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.05, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 31, 256),
        'max_depth': trial.suggest_int('max_depth', 5, 15),
        'min_child_samples': trial.suggest_int('min_child_samples', 20, 100),
        'feature_fraction': trial.suggest_float('feature_fraction', 0.4, 1.0),
        'bagging_fraction': trial.suggest_float('bagging_fraction', 0.4, 1.0),
        'bagging_freq': trial.suggest_int('bagging_freq', 1, 10),
        'lambda_l1': trial.suggest_float('lambda_l1', 1e-8, 10.0, log=True),
        'lambda_l2': trial.suggest_float('lambda_l2', 1e-8, 10.0, log=True),
    }
    
    # Search Space - Class Weights
    w0 = trial.suggest_float('weight_sl', 1.0, 10.0) # SL Penalty
    w1 = trial.suggest_float('weight_tp', 2.0, 20.0) # TP Boost
    w2 = trial.suggest_float('weight_to', 0.1, 1.0)  # TO Penalty
    class_weight = {0: w0, 1: w1, 2: w2}
    
    tscv = TimeSeriesSplit(n_splits=3)
    cv_scores = []
    
    for train_idx, val_idx in tscv.split(X):
        X_t, X_v = X.iloc[train_idx], X.iloc[val_idx]
        y_t, y_v = y.iloc[train_idx], y.iloc[val_idx]
        
        # Scaling within CV
        scaler = StandardScaler()
        X_t_scaled = scaler.fit_transform(X_t)
        X_v_scaled = scaler.transform(X_v)
        
        model = lgb.LGBMClassifier(**params, class_weight=class_weight, n_estimators=500)
        model.fit(
            X_t_scaled, y_t,
            eval_set=[(X_v_scaled, y_v)],
            callbacks=[lgb.early_stopping(30, verbose=False)]
        )
        
        probs = model.predict_proba(X_v_scaled)
        # We want high precision for Class 1 (TP)
        # Only consider signals with prob > 0.5
        preds = (probs[:, 1] >= 0.5).astype(int)
        
        if preds.sum() < 50: # Avoid tiny sample bias
            cv_scores.append(0.0)
            continue
            
        prec = precision_score(y_v == 1, preds, zero_division=0)
        # Recall (captured TPs)
        rec = ( (preds == 1) & (y_v == 1) ).sum() / (y_v == 1).sum()
        
        # F0.5 Score (Weights Precision 2x Recall)
        beta = 0.5
        score = (1 + beta**2) * (prec * rec) / (beta**2 * prec + rec + 1e-9)
        cv_scores.append(score)
        
    return np.mean(cv_scores)

def run_optuna_tuning(trials=30):
    print(f"=== OPTUNA TUNING (HIGH RR 25/10) ===")
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Sample pre-2024 data for tuning
    tuning_df = df.filter(pl.col('timestamp').dt.year() < 2024).sample(n=200000, seed=42).to_pandas()
    
    X = tuning_df[trainer.feature_cols].fillna(0)
    y = tuning_df["buy_label_25_10"].astype(int)
    
    study = optuna.create_study(direction='maximize')
    study.optimize(lambda trial: objective(trial, X, y), n_trials=trials)
    
    print("\n--- Best Trial ---")
    print(f"Value (F0.5): {study.best_value}")
    print("Params:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")
        
    # Save results
    import json
    with open("models/tuning_25_10.json", "w") as f:
        json.dump(study.best_params, f, indent=2)
    print("\nSaved to models/tuning_25_10.json")

if __name__ == "__main__":
    run_optuna_tuning()
