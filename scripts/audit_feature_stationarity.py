
import polars as pl
import pandas as pd
import numpy as np
from datetime import datetime, timezone
import sys
import os
from scipy.stats import ks_2samp

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
except ImportError:
    print("Run from root")
    sys.exit(1)

def audit_feature_stationarity():
    print("=== FEATURE STATIONARITY AUDIT (2023 vs 2025) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # 1. Define Periods
    # Baseline: 2023 (Training End - High Performance)
    # Target: 2025 (OOS - Failed Performance)
    
    start_2023 = datetime(2023, 1, 1, tzinfo=timezone.utc)
    end_2023 = datetime(2024, 1, 1, tzinfo=timezone.utc)
    
    start_2025 = datetime(2025, 1, 1, tzinfo=timezone.utc)
    end_2025 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    
    # Filter Dataframes
    df_2023 = df.filter((pl.col('timestamp') >= start_2023) & (pl.col('timestamp') < end_2023))
    df_2025 = df.filter((pl.col('timestamp') >= start_2025) & (pl.col('timestamp') < end_2025))
    
    print(f"Baseline Data (2023): {len(df_2023):,} rows")
    print(f"Target Data (2025): {len(df_2025):,} rows")
    
    # 2. Features to Audit (Top Alpha Drivers + Common Stats)
    features = [
        # The key suspect for overfitting
        'er_30m_dir_lag', 
        
        # Volatility features
        'avg_dur_5bps', 
        'vol_1h', 
        'range_1h',
        
        # Momentum
        'rsi_14',
        'roc_1h',
        
        # Microstructure / Lags
        'cum_log_ret_reset',
        'dir_cum_sum_reset'
    ]
    
    # Ensure columns exist
    available_feats = [f for f in features if f in df_2023.columns]
    
    results = []
    
    for feat in available_feats:
        # Extract series (drop nulls for stats)
        s1 = df_2023[feat].drop_nulls().to_numpy()
        s2 = df_2025[feat].drop_nulls().to_numpy()
        
        # 1. Statistical Drift (KS Test)
        # H0: Distributions are same. Low p-value (<0.05) => Drift.
        ks_stat, ks_pval = ks_2samp(s1, s2)
        
        # 2. Mean Shift (Effect Size)
        m1, m2 = np.mean(s1), np.mean(s2)
        std1 = np.std(s1)
        
        # Z-score of the shift relative to baseline volatility
        drift_z = (m2 - m1) / (std1 + 1e-9)
        
        results.append({
            'Feature': feat,
            'Mean_2023': m1,
            'Mean_2025': m2,
            'Drift_Z_Score': drift_z,
            'KS_Stat': ks_stat,
            'KS_PVal': ks_pval,
            'Verdict': "DRIFT" if ks_pval < 0.01 and abs(drift_z) > 0.1 else "Stable"
        })
        
    # 3. Report
    res_df = pd.DataFrame(results).sort_values('KS_Stat', ascending=False)
    
    print("\n--- STATIONARITY REPORT ---")
    print(res_df.to_markdown(index=False, floatfmt=".4f"))
    
    print("\nInterpretation:")
    print("- High KS_Stat (> 0.1) implies significant distributional shape change.")
    print("- High Drift_Z (> 0.2) implies significant central tendency shift.")

if __name__ == "__main__":
    audit_feature_stationarity()
