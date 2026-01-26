
import os
import sys
import json
import joblib
from datetime import datetime, timezone
import shutil

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.forge.train import TitanTrainer
from src.forge.mrm import MRMReporter
import src.core.titan_config as cfg
import polars as pl
import pandas as pd

class RetrainService:
    """
    Automates the monthly retraining of Titan models with MRM verification.
    """
    def __init__(self, target_suffix="", wr_hurdle=0.70):
        self.trainer = TitanTrainer()
        self.reporter = MRMReporter()
        self.target_suffix = target_suffix
        self.wr_hurdle = wr_hurdle
        
    def execute_retraining(self):
        print(f"--- STARTING AUTOMATED RETRAINING RUN ({datetime.now(timezone.utc).isoformat()}) ---")
        
        # 1. Train latest candidate
        print("\n[Step 1] Training latest candidate model...")
        meta = self.trainer.train_candidate(target_suffix=self.target_suffix)
        run_id = meta['run_id']
        
        # 2. Run MRM Audit
        print(f"\n[Step 2] Auditing candidate {run_id}...")
        full_df = self.trainer.load_data()
        X_val_full = full_df.to_pandas()
        X_val = X_val_full[meta['features']].fillna(0)
        
        # Use last 3 months for health check
        three_months_ago = datetime.now(timezone.utc) - pd.Timedelta(days=90)
        mask = pd.to_datetime(X_val_full['timestamp']) >= three_months_ago
        val_df = X_val_full[mask].copy()
        
        if len(val_df) < 100:
            print("Insufficient data for health check. Aborting.")
            return
            
        scaler_path = os.path.join(os.path.dirname(meta['buy_path']), "scaler.joblib")
        scaler = joblib.load(scaler_path)
        X_test = scaler.transform(val_df[meta['features']].fillna(0))
        X_test_df = pd.DataFrame(X_test, columns=meta['features'], index=val_df.index)
        
        cand_buy = joblib.load(meta['buy_path'])
        cand_sell = joblib.load(meta['sell_path'])
        
        probs_buy = cand_buy.predict_proba(X_test_df)[:, 1]
        
        label_col = f"buy_label{self.target_suffix}"
        mask_h = probs_buy >= 0.70 # Use fixed threshold for hurdle test
        wr = (val_df[label_col][mask_h] == 1).mean() if mask_h.any() else 0
        
        print(f"Realized Win Rate (Last 90 days) at 0.70 threshold: {wr:.1%}")
        
        # 3. Decision Logic
        if wr >= self.wr_hurdle:
            print(f"SUCCESS: Candidate {run_id} passed survival hurdle ({wr:.1%} >= {self.wr_hurdle:.1%}).")
            self._promote_model(run_id, meta)
        else:
            print(f"FAILED: Candidate {run_id} failed survival hurdle ({wr:.1%} < {self.wr_hurdle:.1%}). No promotion.")

    def _promote_model(self, run_id, meta):
        print(f"Promoting model {run_id} to production...")
        # Overwrite standard candidate files or update production config pointers
        prod_dir = "models/production"
        os.makedirs(prod_dir, exist_ok=True)
        
        shutil.copy(meta['buy_path'], os.path.join(prod_dir, "buy.joblib"))
        shutil.copy(meta['sell_path'], os.path.join(prod_dir, "sell.joblib"))
        shutil.copy(os.path.join(os.path.dirname(meta['buy_path']), "scaler.joblib"), os.path.join(prod_dir, "scaler.joblib"))
        
        with open(os.path.join(prod_dir, "meta.json"), 'w') as f:
            json.dump(meta, f, indent=2)
            
        print("Model promoted to models/production/.")

if __name__ == "__main__":
    # Example: Run 20/20 retraining with 70% WR hurdle
    service = RetrainService(target_suffix="_20", wr_hurdle=0.70)
    service.execute_retraining()
