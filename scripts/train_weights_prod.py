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
    print("Loading Best Class Weights and Hyper-parameters...")
    tuned_params = {}
    class_weight = None
    
    try:
        # Priority: tuning_25_10.json
        tuning_path = "models/tuning_25_10.json"
        if os.path.exists(tuning_path):
            with open(tuning_path, "r") as f:
                raw_data = json.load(f)
                
                # Class Weights
                class_weight = {
                    0: raw_data.get("weight_sl", 1.0),
                    1: raw_data.get("weight_tp", 1.0),
                    2: raw_data.get("weight_to", 1.0)
                }
                
                # Hyper-parameters (all keys that AREN'T weight_*)
                tuned_params = {k: v for k, v in raw_data.items() if not k.startswith("weight_")}
                print(f"Using Tuned Weights: {class_weight}")
                print(f"Using Tuned Params: {tuned_params}")
        else:
            # Fallback to general best weights
            with open("models/best_class_weights.json", "r") as f:
                weights = json.load(f)
                class_weight = {
                    0: weights.get("weight_sl", 1.0),
                    1: weights.get("weight_tp", 1.0),
                    2: weights.get("weight_to", 1.0)
                }
                print(f"Using Basic Weights: {class_weight}")
    except Exception as e:
        print(f"Could not load tuning data: {e}")
        print("Using Defaults...")
        
    trainer = TitanTrainer()
    target_suffix = "_25_10"
    
    meta = trainer.train_candidate(
        dataset_end_date="2024-01-01", 
        prob_threshold=0.50,
        target_suffix=target_suffix,
        model_type='lightgbm',
        class_weight=class_weight,
        buy_params=tuned_params,
        sell_params=tuned_params
    )
    
    print("\n--- Training Complete ---")
    print(f"Meta: {meta}")
    
    # Save as 'latest_weighted_meta.json' for easy pickup by MRM script
    with open("models/latest_weighted_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

if __name__ == "__main__":
    main()
