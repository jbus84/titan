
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

def audit_structural_production():
    print("=== TITAN STRUCTURAL DYNAMIC AUDIT (2025 OOS) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # 1. DEFINE REGIMES
    print("Applying Regime Logic...")
    df = df.with_columns([
        ((pl.col("avg_dur_5bps") < 3.3) & (pl.col("avg_dur_3bps") < 2.5)).alias("is_HighVelocity"),
        ((pl.col("avg_dur_5bps").is_between(3.3, 4.3)) & (pl.col("avg_dur_3bps").is_between(2.0, 2.5))).alias("is_MeanReversion"),
        ((pl.col("avg_dur_5bps") > 7.0) | (pl.col("avg_dur_3bps") > 4.0)).alias("is_StickyChop"),
        ((pl.col("avg_dur_5bps").is_between(5.5, 7.0)) & (pl.col("avg_dur_3bps").is_between(3.0, 3.9))).alias("is_SlowDiffusion"),
    ])
    
    labels_df = pl.read_parquet("data/processed/structural_labels.parquet")
    df = df.join(labels_df, on=["pair", "timestamp"], how="left")
    
    # FILTER FOR 2025
    start_dt = datetime(2025, 1, 1, tzinfo=timezone.utc)
    end_dt = datetime(2026, 1, 1, tzinfo=timezone.utc)
    audit_df = df.filter((pl.col('timestamp') >= start_dt) & (pl.col('timestamp') < end_dt))
    
    # News Filter
    nf = NewsFilter()
    audit_df = nf.apply_filter(audit_df)
    audit_df = audit_df.filter(pl.col('news_restricted') == False)
    
    pdf = audit_df.to_pandas()
    
    # 2. DEFINITION
    # (Pair, Regime, Horizon) -> (ModelBase, Threshold)
    router_map = [
        ("EURGBP", "is_MeanReversion", 25, "eurgbp_meanrev_st25",  0.500),
        ("GBPUSD", "is_HighVelocity",  25, "gbpusd_highvel_st25",  0.520),
        ("EURUSD", "is_HighVelocity",  25, "eurusd_highvel_st25",  0.500),
        ("USDJPY", "is_SlowDiffusion", 25, "usdjpy_slowdiff_st25", 0.505),
        ("USDCAD", "is_HighVelocity",  25, "usdcad_highvel_st25",  0.500),
        ("EURUSD", "is_HighVelocity",  10, "eurusd_highvel_st10",  0.500),
        ("USDJPY", "is_SlowDiffusion", 10, "usdjpy_slowdiff_st10", 0.500),
    ]
    
    models = {}
    feature_cols = None
    
    print("Loading Structural Models...")
    for pair, reg_col, N, model_base, th in router_map:
        if model_base not in models:
            models[model_base] = {
                'buy': joblib.load(f"models/production/v2_structural/{model_base}_buy.joblib"),
                'sell': joblib.load(f"models/production/v2_structural/{model_base}_sell.joblib")
            }
            if feature_cols is None:
                feature_cols = models[model_base]['buy'].feature_name_

    # 3. ROUTING
    trades = []
    
    for pair, reg_col, N, model_base, th in router_map:
        print(f"  Routing {model_base}...")
        mask = (pdf['pair'] == pair) & (pdf[reg_col] == True)
        subset_idx = pdf.index[mask]
        
        if len(subset_idx) == 0: continue
        
        X = pdf.loc[subset_idx, feature_cols].fillna(0)
        p_buy = models[model_base]['buy'].predict_proba(X)[:, 1]
        p_sell = models[model_base]['sell'].predict_proba(X)[:, 1]
        
        label_up = f"buy_label_st{N}"
        label_dn = f"sell_label_st{N}"
        target_up_col = f"target_up_{N}"
        target_dn_col = f"target_dn_{N}"
        
        curr_price_mult = 1.0/1.0
        if "JPY" in pair: curr_price_mult = 1.0/150.0

        for k, idx in enumerate(subset_idx):
            # Buy
            if p_buy[k] > th:
                lbl = pdf.loc[idx, label_up]
                target_bps = pdf.loc[idx, target_up_col] * curr_price_mult * 10000
                res = 'WIN' if lbl == 1.0 else ('LOSS' if lbl == 0.0 else 'TIMEOUT')
                trades.append({'Pair': pair, 'Model': model_base, 'Lookback': N, 'Res': res, 'BPS': target_bps})
            
            # Sell
            elif p_sell[k] > th:
                lbl = pdf.loc[idx, label_dn]
                target_bps = pdf.loc[idx, target_dn_col] * curr_price_mult * 10000
                res = 'WIN' if lbl == 1.0 else ('LOSS' if lbl == 0.0 else 'TIMEOUT')
                trades.append({'Pair': pair, 'Model': model_base, 'Lookback': N, 'Res': res, 'BPS': target_bps})

    # 4. REPORT
    if not trades:
        print("No trades triggered.")
        return
        
    res_df = pd.DataFrame(trades)
    print("\n=== STRUCTURAL PORTFOLIO PERFORMANCE (2025) ===")
    print(f"Total Trades: {len(res_df)}")
    
    completed = res_df[res_df['Res'] != 'TIMEOUT']
    wins = (completed['Res'] == 'WIN').sum()
    wr = wins / len(completed) if len(completed) > 0 else 0
    print(f"Win Rate: {wr:.2%} ({wins} W / {len(completed)-wins} L)")
    
    # PnL Calc
    net_bps = 0
    for _, row in res_df.iterrows():
        if row['Res'] == 'WIN': net_bps += row['BPS']
        elif row['Res'] == 'LOSS': net_bps -= row['BPS']
        else: net_bps -= 2
        
    print(f"Net BPS: {net_bps:,.2f}")
    
    print("\nBy Model:")
    for model in res_df['Model'].unique():
        m_df = res_df[res_df['Model'] == model]
        m_w = (m_df['Res'] == 'WIN').sum()
        m_l = (m_df['Res'] == 'LOSS').sum()
        m_to = (m_df['Res'] == 'TIMEOUT').sum()
        
        # PnL for model
        m_pnl = 0
        for _, r in m_df.iterrows():
            if r['Res'] == 'WIN': m_pnl += r['BPS']
            elif r['Res'] == 'LOSS': m_pnl -= r['BPS']
            else: m_pnl -= 2
            
        print(f"  {model:<20}: {m_pnl:>10,.2f} BPS ({len(m_df)} trades, {m_w/(m_w+m_l):.1%} WR)")

if __name__ == "__main__":
    audit_structural_production()
