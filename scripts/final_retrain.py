import os
import sys

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
from datetime import datetime
from src.forge.train import TitanTrainer
import src.core.titan_config as cfg

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--suffix", type=str, default="", help="Target suffix (e.g. _20)")
    args = parser.parse_args()

    trainer = TitanTrainer()
    
    # Train final model on data up to end of 2024
    meta = trainer.train_candidate(
        dataset_end_date="2025-01-01",
        target_suffix=args.suffix
    )
    
    print(f"Final Survival Model Created: {meta['run_id']} (Suffix: {args.suffix})")
    print(f"Metadata: models/candidates/candidate_{meta['run_id']}_meta.json")

if __name__ == "__main__":
    main()
