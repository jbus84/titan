
import os
import sys
import json
from datetime import datetime

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.forge.train import TitanTrainer
from scripts.run_mrm_manually import run_manual_mrm

def evaluate_10_10():
    print("=== STARTING SYMMETRIC 10/10 EVALUATION (ENHANCED MRM) ===")
    trainer = TitanTrainer()
    
    # 1. Train Symmetric 10/10 Model
    print("\n[Step 1] Training Symmetric 10/10 Model up to 2025-01-01...")
    meta = trainer.train_candidate(dataset_end_date="2025-01-01", target_suffix="_10")
    
    # 2. Run MRM Report
    print("\n[Step 2] Running 2025 MRM Audit...")
    meta_path = os.path.join("models/candidates", f"candidate_{meta['run_id']}_meta.json")
    run_manual_mrm(meta_path)
    
    print("\n=== 10/10 EVALUATION COMPLETE ===")

if __name__ == "__main__":
    evaluate_10_10()
