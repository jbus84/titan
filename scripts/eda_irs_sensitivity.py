
import polars as pl
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
import os
import sys

# Add project root
sys.path.append(os.getcwd())
from src.forge.train import TitanTrainer

def audit_irs_sensitivity():
    print("=== IRS Timeframe Sensitivity Audit (Phase 90.1) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # We'll test EURGBP (our best candidate) at 15m, 1h, and 4h
    timeframes = [
        ('15m', '15m'),
        ('1h', '1h'),
        ('4h', '4h')
    ]
    
    results = []
    
    for tf_label, tf_every in timeframes:
        print(f"\nProcessing Timeframe: {tf_label}...")
        
        # Resample
        df_pivoted = df.select(["timestamp", "pair", "close"])
        df_res = df_pivoted.group_by_dynamic("timestamp", every=tf_every, group_by="pair").agg(pl.col("close").last())
        pdf = df_res.pivot(index="timestamp", on="pair", values="close").to_pandas()
        pdf = pdf.set_index("timestamp").sort_index().ffill().dropna()
        
        # Calculate indices at this TF
        units = pd.DataFrame(index=pdf.index)
        units['USD'] = 1.0
        if 'EURUSD' in pdf.columns: units['EUR'] = pdf['EURUSD']
        if 'GBPUSD' in pdf.columns: units['GBP'] = pdf['GBPUSD']
        if 'USDJPY' in pdf.columns: units['JPY'] = 1.0 / pdf['USDJPY']
        if 'AUDUSD' in pdf.columns: units['AUD'] = pdf['AUDUSD']
        if 'USDCAD' in pdf.columns: units['CAD'] = 1.0 / pdf['USDCAD']
        if 'USDCHF' in pdf.columns: units['CHF'] = 1.0 / pdf['USDCHF']
        if 'NZDUSD' in pdf.columns: units['NZD'] = pdf['NZDUSD']
        curs = units.columns.tolist()
        
        indices = pd.DataFrame(index=units.index)
        for c1 in curs:
            log_cross_rates = []
            for c2 in curs:
                if c1 == c2: continue
                log_cross_rates.append(np.log(units[c1] / units[c2]))
            indices[f"{c1}_INDEX"] = np.exp(np.mean(log_cross_rates, axis=0))
            
        # Analyze EURGBP Gap
        market_price = pdf['EURGBP']
        theory_price = indices['EUR_INDEX'] / indices['GBP_INDEX']
        gap = np.log(market_price) - np.log(theory_price)
        gap = gap - gap.mean()
        
        # Metrics
        adf_p = adfuller(gap.dropna())[1]
        mean_abs_gap_bps = np.abs(gap * 10000).mean()
        std_gap_bps = (gap * 10000).std()
        max_gap_bps = (gap * 10000).max()
        min_gap_bps = (gap * 10000).min()
        kurtosis = gap.kurtosis()
        
        print(f"  Gap Stability (ADF P): {adf_p:.4f}")
        print(f"  Mean Abs Divergence:   {mean_abs_gap_bps:.2f} BPS")
        print(f"  Max/Min Divergence:    {max_gap_bps:.1f} / {min_gap_bps:.1f} BPS")
        print(f"  Kurtosis:              {kurtosis:.1f}")
        
        results.append({
            'Timeframe': tf_label,
            'ADF_P': adf_p,
            'Mean_Gap_BPS': mean_abs_gap_bps,
            'Max_Gap_BPS': max_gap_bps,
            'Min_Gap_BPS': min_gap_bps,
            'Kurtosis': kurtosis
        })
        
    print("\nIRS Timeframe Sensitivity Summary (EURGBP):")
    summary_df = pd.DataFrame(results)
    print(summary_df)
    
    # Interpretation
    print("\nInterpretation:")
    for i, row in summary_df.iterrows():
        if row['Mean_Gap_BPS'] < 5.0:
            print(f"  {row['Timeframe']}: WARNING - Gap too small ({row['Mean_Gap_BPS']:.1f} BPS) to reliably clear execution taxes.")
        elif row['ADF_P'] > 0.05:
            print(f"  {row['Timeframe']}: CAUTION - Non-stationary gap may lead to persistent divergence (momentum).")
        else:
            print(f"  {row['Timeframe']}: VIABLE - Stationarity and magnitude confirmed.")

if __name__ == "__main__":
    audit_irs_sensitivity()
