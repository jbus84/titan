from src.forge.train import TitanTrainer
from src.forge.validate import TitanValidator
from src.forge.promote import TitanPromoter
import json
import os

def run_forge_pipeline(force_promote=False):
    """
    Executes the full Titan Forge lifecycle:
    1. Train Candidate
    2. Validate Candidate
    3. Promote to Production (if valid)
    """
    print("=== TITAN FORGE START ===")
    
    # 1. Train
    trainer = TitanTrainer()
    meta = trainer.train_candidate()
    run_id = meta['run_id']
    meta_path = os.path.join(trainer.model_dir, f"candidate_{run_id}_meta.json")
    
    # 2. Validate
    validator = TitanValidator()
    # OOS date: ideally dynamic (e.g. last 30 days). For now fixed or relative.
    # Let's use a recent date.
    is_valid = validator.validate(meta_path, oos_start_date="2025-01-01")
    
    if is_valid or force_promote:
        if force_promote:
            print("Force Promote enabled. By-passing validation failure (if any).")
            
        # 3. Promote
        promoter = TitanPromoter()
        promoter.promote(meta_path)
        print("=== TITAN FORGE SUCCESS ===")
        return True
    else:
        print("=== TITAN FORGE HALTED (Validation Failed) ===")
        return False

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Force promotion skipping validation")
    args = parser.parse_args()
    
    run_forge_pipeline(force_promote=args.force)
