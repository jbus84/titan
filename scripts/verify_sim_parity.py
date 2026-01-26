
import sys
import os
import pandas as pd
import numpy as np
import polars as pl

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
    from src.forge.mrm_parallel import ParallelMRMReporter
except ImportError:
    print("Run from root")
    sys.exit(1)

def verify_sim_parity():
    print("=== Verifying Simulation vs Label Parity ===")
    trainer = TitanTrainer()
    df = trainer.load_data()
    # 2025 OOS
    df = df.filter(pl.col('timestamp') >= pd.to_datetime("2025-01-01").tz_localize("UTC"))
    pdf = df.to_pandas()
    
    # 1. Pick a few signals where label is 1 (WIN)
    # Using buy_label_5_5 (vel_5 target)
    target = 'buy_label_5_5'
    if target not in pdf.columns:
        print(f"Target {target} missing. Available: {[c for c in pdf.columns if 'label' in c]}")
        return

    win_samples = pdf[pdf[target] == 1].head(100) # Get 100 win samples
    
    reporter = ParallelMRMReporter()
    
    matches = 0
    total = len(win_samples)
    
    print(f"Analyzing {total} 'Label Wins' using MRM Simulator...")
    
    for _, row in win_samples.iterrows():
        # Construct signal
        sig = [{
            'timestamp': row['timestamp'],
            'pair': row['pair'],
            'price': row['close'],
            'tp': 5.0,
            'sl': 5.0
        }]
        
        # Run sim
        trades = reporter._simulate_stacking(sig, pdf)
        if not trades: continue
        
        sim_res = trades[0]['result']
        if sim_res == 'WIN':
            matches += 1
        else:
            # print(f"Mismatch at {row['timestamp']} {row['pair']}: Label=WIN, Sim={sim_res}")
            pass
            
    print(f"\nOUTCOME MATCH RATE: {matches/total:.1%}")
    if matches/total < 0.90:
        print("\n❌ MAJOR DISCREPANCY: MRM Simulator does not match Training Labels.")
        print("This is why the MRM report is negative despite high AUC.")
    else:
        print("\n✅ SIMULATOR MATCHES LABELS.")

if __name__ == "__main__":
    verify_sim_parity()
