
import polars as pl
import pandas as pd
import numpy as np

def debug_geometry():
    print("=== TITAN TRADE GEOMETRY AUDIT ===")
    
    # Load Labels
    labels_df = pl.read_parquet("data/processed/structural_labels.parquet")
    print(f"Loaded {len(labels_df):,} label rows.")
    
    # Load Prices (EURUSD as sample)
    print("Loading EURUSD prices for geometry check...")
    prices = pl.read_parquet("data/ml/features_ohlc_realistic/EURUSD_ohlc.parquet").select(["timestamp", "close"])
    prices = prices.with_columns(pl.lit("EURUSD").alias("pair"))
    
    # Join
    df = labels_df.filter(pl.col("pair") == "EURUSD").join(prices, on=["pair", "timestamp"], how="left")
    
    cols = ["pair", "buy_label_st25", "sell_label_st25", "target_up_25", "target_dn_25", "close"]
    
    # Filter for valid Targets (not null)
    pdf = df.select(cols).drop_nulls().to_pandas()
    
    print(f"Analyzing {len(pdf):,} valid rows (High Velocity Lookback 25)...")
    
    # Calculate Implied BPS
    # Note: target_up_25 is a price delta. We need to convert to BPS.
    
    # Handle JPY pairs scaling
    # If pair contains JPY, 1 BPS = 0.01. Price ~150. target ~0.15.
    # If EURUSD, 1 BPS = 0.0001. Price ~1.10. target ~0.0015.
    # The 'target_up_25' is raw price delta.
    
    # Let's just create a 'target_bps' column
    # For simplicity, assume all are standard scaling for now or just analyze raw ratio
    
    pdf['ratio_up'] = pdf['target_up_25'] / pdf['target_dn_25']
    pdf['ratio_dn'] = pdf['target_dn_25'] / pdf['target_up_25']
    
    print("\n--- Structural R:R Statistics (Target / Stop) ---")
    print(f"Buy Side Mean R:R:  {pdf['ratio_up'].mean():.4f}")
    print(f"Sell Side Mean R:R: {pdf['ratio_dn'].mean():.4f}")
    
    # Now let's look at the labels
    # Win Rate = tp / (tp + sl)
    # Exclude Timeouts (2)
    
    buy_complete = pdf[pdf['buy_label_st25'].isin([0, 1])]
    buy_wins = (buy_complete['buy_label_st25'] == 1).sum()
    buy_wr = buy_wins / len(buy_complete)
    
    print(f"\n--- Win Rate Statistics (Naive Base Rate) ---")
    print(f"Buy Base WR: {buy_wr:.2%} (All Regimes)")
    
    # Expected Value
    # EV = WR * AvgWin - (1-WR) * AvgLoss
    # Let's normalize to BPS approx
    
    avg_win_bps = (buy_complete[buy_complete['buy_label_st25']==1]['target_up_25'] / buy_complete[buy_complete['buy_label_st25']==1]['close']).mean() * 10000
    avg_loss_bps = (buy_complete[buy_complete['buy_label_st25']==0]['target_dn_25'] / buy_complete[buy_complete['buy_label_st25']==0]['close']).mean() * 10000
    
    print(f"\n--- Realized Expectancy (Buy Side) ---")
    print(f"Avg Win:  {avg_win_bps:.2f} BPS")
    print(f"Avg Loss: {avg_loss_bps:.2f} BPS")
    print(f"Realized R:R: {avg_win_bps/avg_loss_bps:.3f}")
    
    ev = buy_wr * avg_win_bps - (1 - buy_wr) * avg_loss_bps
    print(f"Naive EV per Trade: {ev:.2f} BPS")

if __name__ == "__main__":
    debug_geometry()
