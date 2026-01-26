
import polars as pl
import pandas as pd
import joblib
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

def audit_eurusd_microstructure():
    print("=== EURUSD MICRO-STRUCTURE ALPHA AUDIT ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    labels_df = pl.read_parquet("data/processed/structural_labels.parquet")
    df = df.join(labels_df, on=["pair", "timestamp"], how="left")
    
    # DEFINE REGIMES (On-the-fly)
    df = df.with_columns([
        ((pl.col("avg_dur_5bps") < 3.3) & (pl.col("avg_dur_3bps") < 2.5)).alias("is_HighVelocity"),
    ])
    
    pair = "EURUSD"
    N = 25
    model_name = "eurusd_highvel_st25"
    
    # Load Model
    m_buy = joblib.load(f"models/router/{model_name}_buy.joblib")
    m_sell = joblib.load(f"models/router/{model_name}_sell.joblib")
    features = m_buy.feature_name_
    
    # Filter 2025 OOS
    start_dt = datetime(2025, 1, 1, tzinfo=timezone.utc)
    pdf = df.filter((pl.col("pair") == pair) & (pl.col("timestamp") >= start_dt)).to_pandas()
    
    # News Filter
    try:
        nf = NewsFilter()
        nf_df = pl.from_pandas(pdf)
        nf_df = nf.apply_filter(nf_df)
        pdf = nf_df.filter(pl.col('news_restricted') == False).to_pandas()
    except Exception as e:
        print(f"News Filter Error: {e}")

    X = pdf[features].fillna(0)
    pdf['prob_buy'] = m_buy.predict_proba(X)[:, 1]
    pdf['prob_sell'] = m_sell.predict_proba(X)[:, 1]
    
    th = 0.65 # High Conviction Gate
    
    target_up = f"target_up_{N}" # Price units (not BPS)
    target_dn = f"target_dn_{N}"
    
    trades = []
    
    for idx, row in pdf.iterrows():
        # BUY
        if row['prob_buy'] > th and row['is_HighVelocity']:
            tgt_size = row[target_up]
            stop_size = row[target_dn] # For Triple Barrier, usually symmetric or derived?
            # Wait, our label logic:
            # Buy Label 1: Hits High >= Entry + target_up
            # Buy Label 0: Hits Low <= Entry - target_dn
            # So Ratio = target_up / target_dn
            
            res = row[f'buy_label_st{N}']
            pnl_bps = 0
            if res == 1.0: pnl_bps = (tgt_size / row['close']) * 10000
            elif res == 0.0: pnl_bps = -(stop_size / row['close']) * 10000
            elif res == 2.0: pnl_bps = -2.0 # Timeout cost
            
            trades.append({
                'Side': 'Buy',
                'Result': res, # 1=W, 0=L, 2=TO
                'TargetBPS': (tgt_size / row['close']) * 10000,
                'StopBPS': (stop_size / row['close']) * 10000,
                'RR_Ratio': tgt_size / stop_size,
                'PnL': pnl_bps
            })
            
        # SELL
        elif row['prob_sell'] > th and row['is_HighVelocity']:
            tgt_size = row[target_dn]
            stop_size = row[target_up]
            
            res = row[f'sell_label_st{N}']
            pnl_bps = 0
            if res == 1.0: pnl_bps = (tgt_size / row['close']) * 10000
            elif res == 0.0: pnl_bps = -(stop_size / row['close']) * 10000
            elif res == 2.0: pnl_bps = -2.0
            
            trades.append({
                'Side': 'Sell',
                'Result': res,
                'TargetBPS': (tgt_size / row['close']) * 10000,
                'StopBPS': (stop_size / row['close']) * 10000,
                'RR_Ratio': tgt_size / stop_size,
                'PnL': pnl_bps
            })
            
    tdf = pd.DataFrame(trades)
    
    print("\n=== EURUSD STRUCTURAL DECONSTRUCTION (2025 OOS) ===")
    print(f"Total Trades: {len(tdf)}")
    print(f"Win Rate: {(tdf['Result']==1).mean():.2%}")
    print(f"Net PnL: {tdf['PnL'].sum():,.2f} BPS")
    
    print("\n1. TARGET SYMMETRY (Risk:Reward)")
    print(f"Mean Target Size: {tdf['TargetBPS'].mean():.2f} BPS")
    print(f"Mean Stop Size:   {tdf['StopBPS'].mean():.2f} BPS")
    print(f"Mean R:R Ratio:   {tdf['RR_Ratio'].mean():.2f}")
    
    print("\n2. WIN/LOSS SIZE")
    wins = tdf[tdf['Result']==1]
    losses = tdf[tdf['Result']==0]
    print(f"Avg Win:  +{wins['PnL'].mean():.2f} BPS")
    print(f"Avg Loss: {losses['PnL'].mean():.2f} BPS")
    print(f"Realized R:R: {abs(wins['PnL'].mean() / losses['PnL'].mean()):.2f}")
    
    print("\n3. TARGET SIZE DISTRIBUTION")
    print(tdf['TargetBPS'].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]))
    
    # 4. Filter for Tiny Trades (<5 BPS)
    tiny_trades = tdf[tdf['TargetBPS'] < 5.0]
    print(f"\n4. TINY TRADE AUDIT (< 5 BPS)")
    print(f"Count: {len(tiny_trades)} ({len(tiny_trades)/len(tdf):.1%})")
    if len(tiny_trades) > 0:
        print(f"Win Rate: {(tiny_trades['Result']==1).mean():.2%}")
        print(f"Net PnL: {tiny_trades['PnL'].sum():.2f} BPS")
    else:
        print("No tiny trades found.")

if __name__ == "__main__":
    audit_eurusd_microstructure()
