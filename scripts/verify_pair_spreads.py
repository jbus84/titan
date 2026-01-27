
import polars as pl
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint, adfuller
import matplotlib.pyplot as plt
import os
import sys

# Add project root
sys.path.append(os.getcwd())
from src.forge.train import TitanTrainer

def verify_pair_spreads():
    print("=== Pair Spread & Cointegration Analysis (Phase 87.2) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # top pairs to test
    top_pairs = [
        ("AUDUSD", "NZDUSD"),
        ("EURJPY", "USDJPY"),
        ("GBPUSD", "EURUSD"),
        ("NZDCAD", "NZDUSD")
    ]
    
    # Resample to 1H to get stable long-term relations
    df_pivoted = df.select(["timestamp", "pair", "close"])
    df_1h = df_pivoted.group_by_dynamic("timestamp", every="1h", group_by="pair").agg(pl.col("close").last())
    pdf_1h = df_1h.pivot(index="timestamp", on="pair", values="close").to_pandas()
    pdf_1h = pdf_1h.set_index("timestamp").sort_index().ffill().dropna()
    
    results = []
    
    for p1, p2 in top_pairs:
        if p1 not in pdf_1h.columns or p2 not in pdf_1h.columns:
            continue
            
        print(f"\nAnalyzing {p1} vs {p2}...")
        
        y = pdf_1h[p1]
        x = pdf_1h[p2]
        
        # 1. Cointegration Test (Engle-Granger)
        score, pvalue, _ = coint(y, x)
        
        # 2. Linear Regression to find Hedge Ratio (Beta)
        X = sm.add_constant(x)
        model = sm.OLS(y, X).fit()
        beta = model.params[1]
        alpha = model.params[0]
        
        # 3. Construct Spread: y - beta*x - alpha
        spread = y - beta * x - alpha
        
        # 4. ADF Test on Spread (Unit Root test - Stationary = Mean Reverting)
        adf_res = adfuller(spread)
        adf_stat = adf_res[0]
        adf_p = adf_res[1]
        
        # 5. Half-life of Mean Reversion
        # Roughly: lambda from Ornstein-Uhlenbeck process where dS = lambda * (mu - S)dt + sigma * dW
        # lambda can be estimated from regression of spread.diff() on spread.shift(1)
        spread_lag = spread.shift(1)
        spread_diff = spread.diff()
        # Remove first row due to diff
        valid = spread_diff.dropna().index
        model_ou = sm.OLS(spread_diff.loc[valid], spread_lag.loc[valid]).fit()
        lambda_val = model_ou.params[0]
        half_life = -np.log(2) / lambda_val if lambda_val < 0 else np.nan
        
        print(f"  Coint P-Value: {pvalue:.4f}")
        print(f"  ADF P-Value:   {adf_p:.4f}")
        print(f"  Hedge Ratio (Beta): {beta:.4f}")
        print(f"  Half-Life (H):      {half_life:.1f} hours")
        
        results.append({
            'Pair': f"{p1}-{p2}",
            'Coint_P': pvalue,
            'ADF_P': adf_p,
            'Beta': beta,
            'Half_Life': half_life
        })
        
        # Plotting
        os.makedirs("data/plots/statarb/spreads", exist_ok=True)
        
        plt.figure(figsize=(12, 6))
        plt.subplot(2, 1, 1)
        plt.plot(spread)
        plt.title(f"Residual Spread: {p1} - {beta:.2f}*{p2} - {alpha:.2f}")
        plt.axhline(spread.mean(), color='r', linestyle='--')
        
        plt.subplot(2, 1, 2)
        # Z-Score of spread
        rolling_mean = spread.rolling(window=240).mean()
        rolling_std = spread.rolling(window=240).std()
        z_score = (spread - rolling_mean) / rolling_std
        plt.plot(z_score)
        plt.title(f"Rolling Z-Score (240h window)")
        plt.axhline(2.0, color='r', linestyle='--')
        plt.axhline(-2.0, color='r', linestyle='--')
        plt.axhline(0, color='black', alpha=0.5)
        
        plt.tight_layout()
        plt.savefig(f"data/plots/statarb/spreads/analysis_{p1}_{p2}.png")
        plt.close()

    print("\nSummary Results:")
    summary_df = pd.DataFrame(results)
    print(summary_df)

if __name__ == "__main__":
    verify_pair_spreads()
