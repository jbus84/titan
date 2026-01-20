import os
import sys
import pandas as pd
import lightgbm as lgb
import joblib
from sklearn.metrics import roc_auc_score, accuracy_score
import json
from src.forge.train import TitanTrainer
import src.analysis.titan_config as cfg

class TitanValidator:
    """
    Validates a Candidate Model against the Production Model.
    """
    def __init__(self, data_dir="data/ml/features_ohlc", model_dir="models"):
        self.trainer = TitanTrainer(data_dir=data_dir)
        self.model_dir = model_dir
        self.candidate_dir = os.path.join(model_dir, "candidates")
        
    def validate(self, candidate_meta_path: str, oos_start_date: str = "2025-01-01") -> bool:
        """
        Compare Candidate vs Prod on data >= oos_start_date.
        """
        print(f"Validating Candidate: {candidate_meta_path}")
        with open(candidate_meta_path, 'r') as f:
            meta = json.load(f)
            
        # Load Models
        try:
            cand_buy = joblib.load(meta['buy_path'])
            cand_sell = joblib.load(meta['sell_path'])
            
            prod_buy_path = os.path.join(self.model_dir, "prod_buy.joblib")
            prod_sell_path = os.path.join(self.model_dir, "prod_sell.joblib")
            
            prod_buy = joblib.load(prod_buy_path)
            prod_sell = joblib.load(prod_sell_path)
            print("Production Models loaded.")
        except FileNotFoundError:
            print("No Production Model found. Auto-Promote Candidate.")
            return True
            
        # Load Validation Data
        full_df = self.trainer.load_data()
        val_df = full_df.filter(pd.to_datetime(full_df['timestamp']) >= pd.to_datetime(oos_start_date)).to_pandas()
        
        if len(val_df) < 100:
            print("Insufficient validation data!")
            return False
            
        valid_features = meta['features']
        X_val = val_df[valid_features].fillna(0)
        y_buy = (val_df['target_max_gain'] >= cfg.BUY_TARGET_BPS).astype(int)
        y_sell = (val_df['target_max_drop'] <= cfg.SELL_TARGET_BPS).astype(int)
        
        # Inference
        print(f"Evaluating on {len(X_val)} rows (Post-{oos_start_date})...")
        
        # Metrics: AUC
        auc_cand_buy = roc_auc_score(y_buy, cand_buy.predict_proba(X_val)[:, 1])
        auc_prod_buy = roc_auc_score(y_buy, prod_buy.predict_proba(X_val)[:, 1])
        
        auc_cand_sell = roc_auc_score(y_sell, cand_sell.predict_proba(X_val)[:, 1])
        auc_prod_sell = roc_auc_score(y_sell, prod_sell.predict_proba(X_val)[:, 1])
        
        print(f"Buy AUC: Cand={auc_cand_buy:.4f} vs Prod={auc_prod_buy:.4f}")
        print(f"Sell AUC: Cand={auc_cand_sell:.4f} vs Prod={auc_prod_sell:.4f}")
        
        # Criteria: Must not degrade by more than 1% relative
        threshold = 0.99
        buy_pass = auc_cand_buy >= (auc_prod_buy * threshold)
        sell_pass = auc_cand_sell >= (auc_prod_sell * threshold)
        
        if buy_pass and sell_pass:
            print("VALIDATION PASSED.")
            return True
        else:
            print("VALIDATION FAILED (Degradation Detected).")
            return False

if __name__ == "__main__":
    # Test One
    pass
