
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

def audit_fleet_microstructure():
    print("=== FLEET MICRO-STRUCTURE & THEORETICAL PROFILE AUDIT ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    labels_df = pl.read_parquet("data/processed/structural_labels.parquet")
    df = df.join(labels_df, on=["pair", "timestamp"], how="left")
    
    # Define Regimes
    df = df.with_columns([
        ((pl.col("avg_dur_5bps") < 3.3) & (pl.col("avg_dur_3bps") < 2.5)).alias("is_HighVelocity"),
        ((pl.col("avg_dur_5bps").is_between(3.3, 4.3)) & (pl.col("avg_dur_3bps").is_between(2.0, 2.5))).alias("is_MeanReversion"),
        ((pl.col("avg_dur_5bps") > 7.0) | (pl.col("avg_dur_3bps") > 4.0)).alias("is_StickyChop"),
        ((pl.col("avg_dur_5bps").is_between(5.5, 7.0)) & (pl.col("avg_dur_3bps").is_between(3.0, 3.9))).alias("is_SlowDiffusion"),
    ])
    
    # Filter 2025 OOS
    start_dt = datetime(2025, 1, 1, tzinfo=timezone.utc)
    master_pdf = df.filter(pl.col("timestamp") >= start_dt).to_pandas()
    
    # Specialists Map
    fleet = [
        {"pair": "EURUSD", "regime": "is_HighVelocity", "model": "eurusd_highvel_st25", "N": 25},
        {"pair": "GBPUSD", "regime": "is_HighVelocity", "model": "gbpusd_highvel_st25", "N": 25},
        {"pair": "USDCAD", "regime": "is_HighVelocity", "model": "usdcad_highvel_st25", "N": 25},
        {"pair": "USDJPY", "regime": "is_SlowDiffusion", "model": "usdjpy_slowdiff_st25", "N": 25},
        {"pair": "EURGBP", "regime": "is_MeanReversion", "model": "eurgbp_meanrev_st25", "N": 25}
    ]
    
    for spec in fleet:
        print(f"\nAnalyzing {spec['model']} ({spec['regime']})...")
        pair = spec['pair']
        regime = spec['regime']
        model_name = spec['model']
        N = spec['N']
        
        pdf = master_pdf[master_pdf['pair'] == pair].copy()
        
        # Load Model
        try:
            m_buy = joblib.load(f"models/production/v2_structural/{model_name}_buy.joblib")
            m_sell = joblib.load(f"models/production/v2_structural/{model_name}_sell.joblib")
        except:
            print(f"Model missing: {model_name}")
            continue
            
        features = m_buy.feature_name_
        X = pdf[features].fillna(0)
        pdf['prob_buy'] = m_buy.predict_proba(X)[:, 1]
        pdf['prob_sell'] = m_sell.predict_proba(X)[:, 1]
        
        th = 0.60 # Standard Audit Threshold
        
        # Filter for Trades
        trades = []
        target_up = f"target_up_{N}"
        target_dn = f"target_dn_{N}"
        label_buy = f"buy_label_st{N}"
        label_sell = f"sell_label_st{N}"

        for idx, row in pdf.iterrows():
            if not row[regime]: continue
            
            # Buy
            if row['prob_buy'] > th:
                tgt = row[target_up] # Size
                stop = row[target_dn]
                res = row[label_buy]
                
                # convert to BPS for reporting
                p_close = row['close']
                tgt_bps = (tgt / p_close) * 10000
                stop_bps = (stop / p_close) * 10000
                
                pnl = 0
                if res == 1.0: pnl = tgt_bps
                elif res == 0.0: pnl = -stop_bps
                elif res == 2.0: pnl = -2.0
                
                trades.append({
                    'Side': 'Buy', 'Result': res, 'TargetBPS': tgt_bps, 'StopBPS': stop_bps, 'RR': tgt_bps/stop_bps, 'PnL': pnl
                })
                
            # Sell
            elif row['prob_sell'] > th:
                tgt = row[target_dn]
                stop = row[target_up]
                res = row[label_sell]
                
                p_close = row['close']
                tgt_bps = (tgt / p_close) * 10000
                stop_bps = (stop / p_close) * 10000
                
                pnl = 0
                if res == 1.0: pnl = tgt_bps
                elif res == 0.0: pnl = -stop_bps
                elif res == 2.0: pnl = -2.0
                
                trades.append({
                    'Side': 'Sell', 'Result': res, 'TargetBPS': tgt_bps, 'StopBPS': stop_bps, 'RR': tgt_bps/stop_bps, 'PnL': pnl
                })
                
        if not trades:
            print("  No trades found.")
            continue
            
        tdf = pd.DataFrame(trades)
        
        # Metrics
        wr = (tdf['Result'] == 1).mean()
        mean_rr = tdf['RR'].mean()
        mean_tgt = tdf['TargetBPS'].mean()
        mean_stop = tdf['StopBPS'].mean()
        
        # Adjusted WR (1:1 Equivalent)
        gross_win = tdf[tdf['Result']==1]['PnL'].sum()
        gross_loss = abs(tdf[tdf['Result']==0]['PnL'].sum())
        profit_factor = gross_win / gross_loss if gross_loss > 0 else 0
        adj_wr = profit_factor / (profit_factor + 1)
        
        print(f"  Trades: {len(tdf)}")
        print(f"  Win Rate: {wr:.2%}")
        print(f"  R:R (Profile): {mean_rr:.2f}")
        print(f"  Profit Factor: {profit_factor:.2f}")
        print(f"  Adj WR (1:1): {adj_wr:.2%}")
        print(f"  Avg Target: {mean_tgt:.2f} BPS")
        print(f"  Avg Stop:   {mean_stop:.2f} BPS")
        
        if mean_rr < 0.6:
            print("  TYPE: MEAN REVERSION SCALPER (Fading volatility expansion)")
        elif mean_rr > 1.0:
            print("  TYPE: TREND FOLLOWER (Breakout capture)")
        else:
            print("  TYPE: HYBRID STRUCTURAL")

if __name__ == "__main__":
    audit_fleet_microstructure()
