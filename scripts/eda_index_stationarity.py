
import polars as pl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, kpss
import os
import sys

# Ensure root
sys.path.append(os.getcwd())

from src.forge.train import TitanTrainer

def calculate_hurst(series):
    """Calculate the Hurst Exponent to test for mean reversion vs trend."""
    lags = range(2, 100)
    tau = [np.sqrt(np.std(np.subtract(series[lag:], series[:-lag]))) for lag in lags]
    poly = np.polyfit(np.log(lags), np.log(tau), 1)
    return poly[0] * 2.0

def analyze_stationarity():
    print("=== G11 Index Stationarity Deep Dive (Phase 100) ===")
    
    # Load Data (using TitanTrainer for consistency)
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    print(f"Loaded Raw Rows: {len(df)}")
    
    # Check if we have data
    if len(df) == 0:
        print("Error: Trainer loaded 0 rows.")
        return

    # Resample to 4H (Macro Structure)
    # Pivot to wide format
    df_pivoted = df.select(["timestamp", "pair", "mid_close"])
    # Sort first
    df_pivoted = df_pivoted.sort("timestamp")
    
    df_4h = df_pivoted.group_by_dynamic("timestamp", every="4h", group_by="pair").agg(pl.col("mid_close").last())
    
    # Pivot checks
    if len(df_4h) == 0:
        print("Error: Resampling produced 0 rows.")
        # Maybe group_by_dynamic failed? using simple pivot directly?
        return

    pdf = df_4h.pivot(index="timestamp", on="pair", values="mid_close").to_pandas()
    pdf = pdf.set_index("timestamp").sort_index().ffill() # Don't dropna aggressively yet
    
    # Filter rows where we have at least 80% coverage
    threshold = int(len(pdf.columns) * 0.8)
    pdf = pdf.dropna(thresh=threshold)
    
    print(f"Data range: {pdf.index.min()} to {pdf.index.max()}")
    print(f"Total Bars: {len(pdf)}")
    
    # Construct G11 Indices
    # Unit definitions (Base vs Quote)
    units = pd.DataFrame(index=pdf.index)
    units['USD'] = 1.0
    
    # Map pairs to single currency units relative to USD
    # If pair is XXXUSD, then Unit(XXX) = Rate
    # If pair is USDXXX, then Unit(XXX) = 1/Rate
    
    # G11 Components
    components = ['EUR', 'GBP', 'JPY', 'AUD', 'CAD', 'CHF', 'NZD', 'XAU', 'XAG', 'XBR']
    
    if 'EURUSD' in pdf.columns: units['EUR'] = pdf['EURUSD']
    if 'GBPUSD' in pdf.columns: units['GBP'] = pdf['GBPUSD']
    if 'USDJPY' in pdf.columns: units['JPY'] = 1.0 / pdf['USDJPY']
    if 'AUDUSD' in pdf.columns: units['AUD'] = pdf['AUDUSD']
    if 'USDCAD' in pdf.columns: units['CAD'] = 1.0 / pdf['USDCAD']
    if 'USDCHF' in pdf.columns: units['CHF'] = 1.0 / pdf['USDCHF']
    if 'NZDUSD' in pdf.columns: units['NZD'] = pdf['NZDUSD']
    if 'XAUUSD' in pdf.columns: units['XAU'] = pdf['XAUUSD']
    if 'XAGUSD' in pdf.columns: units['XAG'] = pdf['XAGUSD']
    if 'XBRUSD' in pdf.columns: units['XBR'] = pdf['XBRUSD']
    
    # Construct Indices (Geometric Mean of Cross Rates)
    # Index(C1) = GeomMean( C1/C2 for C2 in Basket )
    print("Constructing G11 Indices...")
    
    indices = pd.DataFrame(index=units.index)
    
    # Only use components that actually exist in the data
    available_components = [c for c in components if c in units.columns]
    basket_cols = ['USD'] + available_components
    
    print(f"Basket Constituents: {basket_cols}")
    
    for c1 in basket_cols:
        cross_rates = []
        for c2 in basket_cols:
            if c1 == c2: continue
            cross_rates.append(units[c1] / units[c2])
        
        # Geom Mean (Handle NaNs robustly)
        # Convert list of series to 2D array
        rates_matrix = np.array([r.values for r in cross_rates])
        log_rates = np.log(rates_matrix)
        
        # Use nanmean along axis 0 (time) ?? No, axis 0 here is component-axis if we stacked them?
        # Stack: (Components, Time)
        # Axis 0 = Components.
        mean_log = np.nanmean(log_rates, axis=0)
        indices[f"{c1}_INDEX"] = np.exp(mean_log)
        
    print(f"Indices Built: {indices.columns.tolist()}")
    print(f"Index Nulls:\n{indices.isna().sum()}")
    
    # Analyze EURGBP Gap
    c_base = 'EUR'
    c_quote = 'GBP'
    pair = 'EURGBP'
    
    if pair not in pdf.columns:
        print(f"Error: {pair} not in data.")
        return

    market_price = pdf[pair]
    
    idx_base = indices[f"{c_base}_INDEX"]
    idx_quote = indices[f"{c_quote}_INDEX"]
    
    # Align
    # Ensure they share validation
    valid_mask = idx_base.notna() & idx_quote.notna() & market_price.notna()
    
    if valid_mask.sum() < 100:
        print("Error: Less than 100 valid overlapping bars for analysis.")
        return

    theory_price = idx_base / idx_quote
    
    # Gap (Log Divergence)
    gap = np.log(market_price) - np.log(theory_price)
    
    # Clean Gap
    gap_clean = gap.dropna()
    print(f"Valid Gap Bars: {len(gap_clean)}")
    
    if len(gap_clean) < 50:
        print("Error: Gap series mostly empty.")
        return
        
    # 1. Visual Inspection
    plt.figure(figsize=(12, 8))
    plt.subplot(2, 1, 1)
    plt.plot(market_price, label='Market Price', alpha=0.7)
    plt.plot(theory_price, label='G11 Implied Price', alpha=0.7)
    plt.title(f"{pair} vs G11 Implied Value (4H)")
    plt.legend()
    
    plt.subplot(2, 1, 2)
    plt.plot(gap, label='Log Divergence (Gap)', color='purple')
    plt.axhline(0, color='black', linestyle='--')
    plt.title("Structural Gap (Stationarity Target)")
    plt.legend()
    plt.tight_layout()
    os.makedirs("docs/assets/irs", exist_ok=True)
    plt.savefig("docs/assets/irs/stationarity_audit.png")
    print("Plot saved to docs/assets/irs/stationarity_audit.png")
    
    # 2. Statistical Tests
    print("\n--- Statistical Stationarity Tests ---")
    
    # ADF Test (Null: Non-Stationary / Unit Root)
    # If P < 0.05, we Reject Null -> Stationary
    adf_result = adfuller(gap.dropna())
    print(f"ADF Statistic: {adf_result[0]:.4f}")
    print(f"ADF P-Value:   {adf_result[1]:.4f}")
    if adf_result[1] < 0.05:
        print("  => REJECT Null. Series is STATIONARY.")
    else:
        print("  => FAIL to Reject Null. Series MAY BE Non-Stationary (Random Walk).")
        
    # KPSS Test (Null: Stationary)
    # If P < 0.05, we Reject Null -> Non-Stationary
    kpss_result = kpss(gap.dropna(), regression='c', nlags="auto")
    print(f"KPSS Statistic: {kpss_result[0]:.4f}")
    print(f"KPSS P-Value:   {kpss_result[1]:.4f}")
    if kpss_result[1] < 0.05:
        print("  => REJECT Null. Series is NON-STATIONARY.")
    else:
        print("  => FAIL to Reject Null. Series is STATIONARY.")
        
    # Hurst Exponent
    # H = 0.5 (Random Walk), H < 0.5 (Mean Reverting), H > 0.5 (Trending)
    hurst = calculate_hurst(gap.dropna().values)
    print(f"Hurst Exponent: {hurst:.4f}")
    if hurst < 0.5:
        print("  => Mean Reverting Regime")
    elif hurst > 0.5:
        print("  => Trending Regime")
    else:
        print("  => Random Walk")
        
    # Half-Life Calculation (Ornstein-Uhlenbeck)
    # dy(t) = -lambda * y(t-1)
    y_lag = gap.shift(1).dropna()
    y_diff = gap.diff().dropna()
    res = np.linalg.lstsq(y_lag.values.reshape(-1, 1), y_diff.values, rcond=None)
    lam = -res[0][0]
    half_life = np.log(2) / lam
    print(f"Estimated Half-Life: {half_life:.1f} bars ({half_life/6:.1f} Days)")
    
    # Z-Score Capping Check
    # How often does it exceed 2.0 Sigma?
    z = (gap - gap.mean()) / gap.std()
    pct_extreme = (z.abs() > 2.0).mean()
    print(f"Time spent > 2.0 Sigma: {pct_extreme:.2%}")

if __name__ == "__main__":
    analyze_stationarity()
