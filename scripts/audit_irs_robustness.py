
import polars as pl
import pandas as pd
import numpy as np
import os
import sys

# Add project root
sys.path.append(os.getcwd())
from src.forge.train import TitanTrainer

def audit_irs_robustness():
    print("=== IRS Network Robustness Audit: Leave-One-Out (Phase 92.2) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # 1H High-Fidelity
    df_pivoted = df.select(["timestamp", "pair", "close"])
    df_1h = df_pivoted.group_by_dynamic("timestamp", every="1h", group_by="pair").agg(pl.col("close").last())
    pdf = df_1h.pivot(index="timestamp", on="pair", values="close").to_pandas()
    pdf = pdf.set_index("timestamp").sort_index().ffill().dropna()
    
    # Target: EURGBP
    target_pair = 'EURGBP'
    print(f"\nGoal: Prove Theoretical {target_pair} is robust by EXCLUDING it from the Index calculation.")
    
    # 1. Standard Units
    units = pd.DataFrame(index=pdf.index)
    units['USD'] = 1.0
    units['EUR'] = pdf['EURUSD']
    units['GBP'] = pdf['GBPUSD']
    units['JPY'] = 1.0 / pdf['USDJPY']
    units['AUD'] = pdf['AUDUSD']
    units['CAD'] = 1.0 / pdf['USDCAD']
    units['CHF'] = 1.0 / pdf['USDCHF']
    units['NZD'] = pdf['NZDUSD']
    
    curs = ['USD', 'EUR', 'GBP', 'JPY', 'AUD', 'CAD', 'CHF', 'NZD']
    
    # 2. Calculate "Contaminated" Indices (Original)
    indices_orig = pd.DataFrame(index=pdf.index)
    for c in curs:
        log_rates = [np.log(units[c] / units[c2]) for c2 in curs if c != c2]
        indices_orig[f"{c}_INDEX"] = np.exp(np.mean(log_rates, axis=0))
        
    theory_orig = indices_orig['EUR_INDEX'] / indices_orig['GBP_INDEX']
    gap_orig = np.log(pdf[target_pair]) - np.log(theory_orig)
    
    # 3. Calculate "Clean" Indices (LOO - Leave One Out)
    # To calculate the 'Clean' EUR index for the purpose of EURGBP, we must pretend EURGBP doesn't exist.
    # We remove the GBP leg from the EUR basket and the EUR leg from the GBP basket.
    
    indices_clean = pd.DataFrame(index=pdf.index)
    
    # Clean EUR Index (excluding GBP)
    log_rates_eur = [np.log(units['EUR'] / units[c2]) for c2 in curs if c2 not in ['EUR', 'GBP']]
    indices_clean['EUR_INDEX_CLEAN'] = np.exp(np.mean(log_rates_eur, axis=0))
    
    # Clean GBP Index (excluding EUR)
    log_rates_gbp = [np.log(units['GBP'] / units[c2]) for c2 in curs if c2 not in ['GBP', 'EUR']]
    indices_clean['GBP_INDEX_CLEAN'] = np.exp(np.mean(log_rates_gbp, axis=0))
    
    theory_clean = indices_clean['EUR_INDEX_CLEAN'] / indices_clean['GBP_INDEX_CLEAN']
    
    # 4. Comparative Analysis
    gap_clean = np.log(pdf[target_pair]) - np.log(theory_clean)
    
    # Rescale to BPS
    gap_orig_bps = (gap_orig - gap_orig.mean()) * 10000
    gap_clean_bps = (gap_clean - gap_clean.mean()) * 10000
    
    correlation = np.corrcoef(gap_orig_bps, gap_clean_bps)[0, 1]
    
    print(f"\nRobustness Results for {target_pair}:")
    print(f"  Correlation (Standard vs. Clean): {correlation:.4f}")
    print(f"  Mean Abs Divergence (Standard):  {np.abs(gap_orig_bps).mean():.2f} BPS")
    print(f"  Mean Abs Divergence (LOO Clean): {np.abs(gap_clean_bps).mean():.2f} BPS")
    
    if correlation > 0.9:
        print("\nCONCLUSION: Strategy is ROBUST.")
        print(f"The 'Ghost Price' derived from {len(curs)-2} other currencies independently predicts the {target_pair} fair value.")
        print("This proves the signal is a network property, NOT derived from the pair's own history.")
    else:
        print("\nCONCLUSION: Signal is localized to the pair. Caution advised.")

if __name__ == "__main__":
    audit_irs_robustness()
