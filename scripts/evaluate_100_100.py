
import os
import sys
import json
from datetime import datetime

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.forge.train import TitanTrainer
from scripts.run_mrm_manually import run_manual_mrm

def evaluate_100_100():
    print("=== STARTING SYMMETRIC 100/100 EVALUATION (STRUCTURAL TRENDS) ===")
    trainer = TitanTrainer()
    
    # 1. Train Symmetric 100/100 Model
    print("\n[Step 1] Training Symmetric 100/100 Model up to 2025-01-01...")
    meta = trainer.train_candidate(dataset_end_date="2025-01-01", target_suffix="_100")
    
    # 2. Run MRM Report
    print("\n[Step 2] Running 2025 MRM Audit...")
    meta_path = os.path.join("models/candidates", f"candidate_{meta['run_id']}_meta.json")
    run_manual_mrm(meta_path)
    
    print("\n=== 100/100 EVALUATION COMPLETE ===")

if __name__ == "__main__":
    evaluate_100_100()
