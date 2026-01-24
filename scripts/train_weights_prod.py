#!/usr/bin/env python3
"""
Train Production Model with Optimized Class Weights.
"""
import os
import sys
import json

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.forge.train import TitanTrainer

def main():
    print("Loading Best Class Weights...")
    try:
        with open("models/best_class_weights.json", "r") as f:
            weights = json.load(f)
            # Keys in JSON are strings, convert to int for class labels
            class_weight = {int(k): v for k, v in weights.items()}
            print(f"Using Weights: {class_weight}")
    except Exception as e:
        print(f"Could not load best weights: {e}")
        print("Using Unweighted (None)...")
        class_weight = None
        
    trainer = TitanTrainer()
    target_suffix = "_5"
    
    meta = trainer.train_candidate(
        dataset_end_date="2024-01-01", 
        prob_threshold=0.50,
        target_suffix=target_suffix,
        model_type='lightgbm',
        class_weight=class_weight
    )
    
    print("\n--- Training Complete ---")
    print(f"Meta: {meta}")
    
    # Save as 'latest_weighted_meta.json' for easy pickup by MRM script
    with open("models/latest_weighted_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

if __name__ == "__main__":
    main()
