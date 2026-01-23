import os
import shutil
import json
from datetime import datetime

class TitanPromoter:
    """
    Promotes a Candidate model to Production.
    """
    def __init__(self, model_dir="models"):
        self.model_dir = model_dir
        
    def promote(self, candidate_meta_path: str):
        print(f"Promoting Candidate: {candidate_meta_path}")
        with open(candidate_meta_path, 'r') as f:
            meta = json.load(f)
            
        cand_buy = meta['buy_path']
        cand_sell = meta['sell_path']
        # Scaler path is in the same directory as models
        cand_scaler = os.path.join(os.path.dirname(cand_buy), "scaler.joblib")
        
        prod_buy = os.path.join(self.model_dir, "prod_buy.joblib")
        prod_sell = os.path.join(self.model_dir, "prod_sell.joblib")
        prod_scaler = os.path.join(self.model_dir, "prod_scaler.joblib")
        
        # 1. Backup Existing
        if os.path.exists(prod_buy):
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_dir = os.path.join(self.model_dir, "archive", ts)
            os.makedirs(backup_dir, exist_ok=True)
            
            shutil.copy(prod_buy, os.path.join(backup_dir, "prod_buy.joblib"))
            shutil.copy(prod_sell, os.path.join(backup_dir, "prod_sell.joblib"))
            if os.path.exists(prod_scaler):
                shutil.copy(prod_scaler, os.path.join(backup_dir, "prod_scaler.joblib"))
            print(f"Archived current production to {backup_dir}")
            
        # 2. Promote New
        shutil.copy(cand_buy, prod_buy)
        shutil.copy(cand_sell, prod_sell)
        if os.path.exists(cand_scaler):
            shutil.copy(cand_scaler, prod_scaler)
            print("Promoted feature scaler.")
        
        # 3. Update Manifest
        manifest_path = os.path.join(self.model_dir, "manifest.json")
        entry = {
            "promoted_at": datetime.now().isoformat(),
            "candidate_id": meta['run_id'],
            "metrics": meta.get('metrics', {}) # TODO: Pass metrics from validation
        }
        
        history = []
        if os.path.exists(manifest_path):
            with open(manifest_path, 'r') as f:
                history = json.load(f)
                
        history.append(entry)
        
        with open(manifest_path, 'w') as f:
            json.dump(history, f, indent=2)
            
        print("PROMOTION COMPLETE. API will pick up new model on restart.")

if __name__ == "__main__":
    pass
