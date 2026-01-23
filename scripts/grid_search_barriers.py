
import os
import sys
import json
from datetime import datetime

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.forge.train import TitanTrainer
from scripts.run_mrm_manually import run_manual_mrm

def run_grid_search():
    barriers = [30, 40, 60]
    print(f"=== STARTING SYMMETRIC BARRIER GRID SEARCH: {barriers} ===")
    
    trainer = TitanTrainer()
    reports = []
    
    for bps in barriers:
        suffix = f"_{bps}"
        print(f"\n--- Evaluating Symmetric {bps}/{bps} setup ---")
        
        # 1. Train
        print(f"[Step 1] Training Symmetric {bps}/{bps} Model...")
        meta = trainer.train_candidate(dataset_end_date="2025-01-01", target_suffix=suffix)
        
        # 2. MRM Report
        print(f"[Step 2] Running 2025 MRM Audit...")
        meta_path = os.path.join("models/candidates", f"candidate_{meta['run_id']}_meta.json")
        report_path = run_manual_mrm(meta_path)
        
        reports.append({
            "bps": bps,
            "run_id": meta['run_id'],
            "report": report_path
        })
        
    print("\n=== GRID SEARCH COMPLETE ===")
    for r in reports:
        print(f"BPS: {r['bps']} | RunID: {r['run_id']} | Report: {r['report']}")

if __name__ == "__main__":
    run_grid_search()
