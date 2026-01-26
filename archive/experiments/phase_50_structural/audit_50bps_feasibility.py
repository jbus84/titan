
import polars as pl
import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime, timezone

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
    from src.strategy.news_filter import NewsFilter
except ImportError:
    print("Run from root")
    sys.exit(1)

def audit_50bps_feasibility():
    print("=== 50bps TARGET FEASIBILITY AUDIT (2018-2025) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # 2. DEFINE REGIMES
    df = df.with_columns([
        ((pl.col("avg_dur_5bps") < 3.3) & (pl.col("avg_dur_3bps") < 2.5)).alias("HighVelocity"),
        ((pl.col("avg_dur_5bps").is_between(3.3, 4.3)) & (pl.col("avg_dur_3bps").is_between(2.0, 2.5))).alias("MeanReversion"),
        ((pl.col("avg_dur_5bps").is_between(5.5, 7.0)) & (pl.col("avg_dur_3bps").is_between(3.0, 3.9))).alias("SlowDiffusion"),
    ])
    
    # 3. SEGMENTS (Survivors)
    segments = [
        ("EURGBP", "MeanReversion", "eurgbp_meanrev"),
        ("GBPUSD", "HighVelocity", "gbpusd_highvel"),
        ("EURUSD", "HighVelocity", "eurusd_highvel"),
        ("USDJPY", "SlowDiffusion", "usdjpy_slowdiff"),
        ("EURUSD", "MeanReversion", "eurusd_meanrev"),
        # ("USDCAD", "HighVelocity", "usdcad_highvel"), # Failed 20bps, maybe 50 is better?
    ]
    
    # 4. FILTER PERIODS
    periods = {
        "TRAIN (2018-2023)": (datetime(2018, 1, 1, tzinfo=timezone.utc), datetime(2024, 1, 1, tzinfo=timezone.utc)),
        "TEST (2024)": (datetime(2024, 1, 1, tzinfo=timezone.utc), datetime(2025, 1, 1, tzinfo=timezone.utc)),
        "TEST (2025)": (datetime(2025, 1, 1, tzinfo=timezone.utc), datetime(2026, 1, 1, tzinfo=timezone.utc)),
    }
    
    results = []
    
    cols_to_check = ['buy_label_50', 'sell_label_50']
    
    # Pre-filter for speed
    # Ensure columns exist
    for c in cols_to_check:
        if c not in df.columns:
            print(f"Error: {c} missing.")
            return

    for period_name, (start, end) in periods.items():
        print(f"\nAnalyzing {period_name}...")
        period_df = df.filter((pl.col('timestamp') >= start) & (pl.col('timestamp') < end))
        
        # News Filter (Standard)
        nf = NewsFilter()
        period_df = nf.apply_filter(period_df)
        period_df = period_df.filter(pl.col('news_restricted') == False)
        
        pdf = period_df.to_pandas()
        
        for pair, regime_name, label_id in segments:
            mask = (pdf['pair'] == pair) & (pdf[regime_name] == True)
            subset = pdf.loc[mask]
            
            if len(subset) == 0: continue
            
            # Combine Buy/Sell for general feasibility
            # 1=WIN, 0=LOSS, 2=TIMEOUT
            
            outcomes = []
            outcomes.extend(subset['buy_label_50'].dropna().values)
            outcomes.extend(subset['sell_label_50'].dropna().values)
            
            if not outcomes: continue
            
            outcomes = np.array(outcomes)
            
            n_starts = len(outcomes)
            n_wins = np.sum(outcomes == 1.0)
            n_losses = np.sum(outcomes == 0.0)
            n_timeouts = np.sum(outcomes == 2.0)
            
            wr_raw = n_wins / n_starts
            wr_active = n_wins / (n_wins + n_losses) if (n_wins+n_losses) > 0 else 0
            timeout_rate = n_timeouts / n_starts
            
            results.append({
                "Period": period_name,
                "Segment": f"{pair} ({regime_name})",
                "Events": n_starts,
                "WinRate_Raw": wr_raw,
                "WinRate_Active": wr_active,
                "Timeout_Rate": timeout_rate
            })
            
    res_df = pd.DataFrame(results)
    print("\n=== 50bps FEASIBILITY REPORT ===")
    print(res_df.sort_values(["Segment", "Period"]).to_string(index=False, float_format="%.2f"))

if __name__ == "__main__":
    audit_50bps_feasibility()
