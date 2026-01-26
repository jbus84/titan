
import os
import sys
import json
import joblib
from datetime import datetime

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.forge.train import TitanTrainer
from scripts.run_mrm_manually import run_manual_mrm

def evaluate_symmetric():
    print("=== STARTING SYMMETRIC 20/20 EVALUATION ===")
    trainer = TitanTrainer()
    
    # 1. Train Symmetric Model (End of 2024)
    print("\n[Step 1] Training Symmetric Model up to 2025-01-01...")
    meta = trainer.train_candidate(dataset_end_date="2025-01-01", target_suffix="_20")
    
    # 2. Run MRM Report (2025)
    print("\n[Step 2] Running 2025 MRM Report for Symmetric Model...")
    meta_path = os.path.join("models/candidates", f"candidate_{meta['run_id']}_meta.json")
    run_manual_mrm(meta_path)
    
    print("\n=== SYMMETRIC EVALUATION COMPLETE ===")

if __name__ == "__main__":
    evaluate_symmetric()
