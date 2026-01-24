#!/usr/bin/env python3
"""
Optuna Tuning for Class Weights (LightGBM)

Optimizes custom class weights for the 3-class problem (0:SL, 1:TP, 2:TO)
to maximize Utility (Net PnL proxy or Weighted F1).
"""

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
from sklearn.metrics import log_loss, f1_score

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.forge.train import TitanTrainer
import src.core.titan_config as cfg

def objective(trial, X_pre24, y_pre24, X_val24, y_val24):
    # Strategy: Custom Weights
    # 0 (SL): Usually high penalty.
    # 1 (TP): The target we want to recall.
    # 2 (TO): Neutral/Noise.
    
    # Range: 0.1 to 10.0
    w0 = trial.suggest_float('weight_sl', 0.5, 5.0)
    w1 = trial.suggest_float('weight_tp', 1.0, 10.0) # Boost TP
    w2 = trial.suggest_float('weight_to', 0.1, 1.0)  # Downweight Timeouts
    
    class_weight = {0: w0, 1: w1, 2: w2}
    
    params = cfg.LGB_PARAMS_BUY.copy()
    params['n_jobs'] = -1
    
    # 3-Fold TimeSeriesSplit on pre-2024
    tscv = TimeSeriesSplit(n_splits=3)
    cv_scores = []
    
    for train_idx, test_idx in tscv.split(X_pre24):
        X_t_raw, X_v_raw = X_pre24.iloc[train_idx], X_pre24.iloc[test_idx]
        y_t, y_v = y_pre24.iloc[train_idx], y_pre24.iloc[test_idx]
        
        scaler = StandardScaler()
        X_t = scaler.fit_transform(X_t_raw)
        X_v = scaler.transform(X_v_raw)
        
        # Use LGBMClassifier for easy weight handling
        model = lgb.LGBMClassifier(**params, class_weight=class_weight)
        
        # Fit
        model.fit(
            X_t, y_t,
            eval_set=[(X_v, y_v)],
            callbacks=[lgb.early_stopping(30, verbose=False)]
        )
        
        # Eval: We care about Precision on Class 1 (TP) at high confidence
        probs = model.predict_proba(X_v)
        # Check precision at 0.5 threshold
        t = 0.5
        preds_1 = (probs[:, 1] > t)
        
        if preds_1.sum() == 0:
            precision = 0
        else:
            tp = ((preds_1) & (y_v == 1)).sum()
            precision = tp / preds_1.sum()
            
        # Also care about recall (volume)
        recall = ((preds_1) & (y_v == 1)).sum() / (y_v == 1).sum()
        
        # Cosmetic Score: F1 or Custom Utility
        # Let's optimize for F0.5 score (emphasis on precision) of Class 1
        # fbeta_score(y_v, preds, beta=0.5, labels=[1], average='macro')?
        # Simpler:
        score = (1 + 0.5**2) * (precision * recall) / ((0.5**2 * precision) + recall + 1e-9)
        cv_scores.append(score)
        
    # Check on 2024 Holdout
    scaler_full = StandardScaler()
    X_pre24_scaled = scaler_full.fit_transform(X_pre24)
    X_val24_scaled = scaler_full.transform(X_val24)
    
    model_24 = lgb.LGBMClassifier(**params, class_weight=class_weight)
    model_24.fit(
        X_pre24_scaled, y_pre24,
        eval_set=[(X_val24_scaled, y_val24)],
        callbacks=[lgb.early_stopping(30, verbose=False)]
    )
    
    probs_24 = model_24.predict_proba(X_val24_scaled)
    preds_1_24 = (probs_24[:, 1] > 0.5)
    
    if preds_1_24.sum() == 0:
        prec_24 = 0
    else:
        prec_24 = ((preds_1_24) & (y_val24 == 1)).sum() / preds_1_24.sum()
    
    rec_24 = ((preds_1_24) & (y_val24 == 1)).sum() / (y_val24 == 1).sum()
    f05_24 = (1.25) * (prec_24 * rec_24) / ((0.25 * prec_24) + rec_24 + 1e-9)
    
    avg_score = (np.mean(cv_scores) * 0.4 + f05_24 * 0.6)
    return avg_score

def run_tuning(suffix="_5", trials=20):
    print(f"--- TUNING CLASS WEIGHTS (Target {suffix}) ---")
    trainer = TitanTrainer()
    full_df = trainer.load_data()
    
    pre24_pl = full_df.filter(pl.col('timestamp').dt.year() < 2024).sample(n=100000, seed=42)
    val24_pl = full_df.filter(pl.col('timestamp').dt.year() == 2024)
    
    pre24_df = pre24_pl.to_pandas()
    val24_df = val24_pl.to_pandas()
    
    X_pre24 = pre24_df[trainer.feature_cols].fillna(0)
    X_val24 = val24_df[trainer.feature_cols].fillna(0)
    
    label_col = f"buy_label{suffix}" # Tuning on Buy side only for speed
    y_pre24 = pre24_df[label_col].astype(int)
    y_val24 = val24_df[label_col].astype(int)
    
    study = optuna.create_study(direction='maximize')
    study.optimize(lambda trial: objective(trial, X_pre24, y_pre24, X_val24, y_val24), n_trials=trials)
    
    print(f"Best Trial F0.5 Score: {study.best_value:.4f}")
    print(f"Best Weights: {study.best_params}")
    
    # Save
    import json
    with open("models/best_class_weights.json", "w") as f:
        json.dump(study.best_params, f, indent=2)

if __name__ == "__main__":
    run_tuning()
