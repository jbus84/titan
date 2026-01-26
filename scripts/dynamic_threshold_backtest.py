
import os
import sys
import polars as pl
import pandas as pd
import lightgbm as lgb
import joblib
import numpy as np
from datetime import datetime, timezone, timedelta
from dateutil.relativedelta import relativedelta
import json

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
    from src.strategy.news_filter import NewsFilter
except ImportError:
    print("Run from root")
    sys.exit(1)

def dynamic_threshold_backtest_v2():
    print("=== TITAN DYNAMIC THRESHOLD BACKTEST V2 (2024-2025) ===")
    print(">>> LOGIC: Adaptive Kill-Switch + Survivor Fleet <<<")
    
    trainer = TitanTrainer()
    full_df = trainer.load_data()
    nf = NewsFilter()
    
    # 1. DEFINE REGIMES
    full_df = full_df.with_columns([
        ((pl.col("avg_dur_5bps") < 3.3) & (pl.col("avg_dur_3bps") < 2.5)).alias("is_HighVelocity"),
        ((pl.col("avg_dur_5bps").is_between(3.3, 4.3)) & (pl.col("avg_dur_3bps").is_between(2.0, 2.5))).alias("is_MeanReversion"),
        ((pl.col("avg_dur_5bps") > 7.0) | (pl.col("avg_dur_3bps") > 4.0)).alias("is_StickyChop"),
        ((pl.col("avg_dur_5bps").is_between(5.5, 7.0)) & (pl.col("avg_dur_3bps").is_between(3.0, 3.9))).alias("is_SlowDiffusion"),
    ])
    
    # 2. SURVIVOR FLEET (The 6 winners from Phase 29)
    specialists = [
        {"pair": "EURGBP", "regime": "is_MeanReversion", "target": 25, "name": "eurgbp_meanrev_25"},
        {"pair": "GBPUSD", "regime": "is_HighVelocity",  "target": 25, "name": "gbpusd_highvel_25"},
        {"pair": "EURUSD", "regime": "is_HighVelocity",  "target": 25, "name": "eurusd_highvel_25"},
        {"pair": "EURUSD", "regime": "is_HighVelocity",  "target": 10, "name": "eurusd_highvel_10"},
        {"pair": "USDJPY", "regime": "is_SlowDiffusion", "target": 10, "name": "usdjpy_slowdiff_10"},
        {"pair": "USDJPY", "regime": "is_SlowDiffusion", "target": 25, "name": "usdjpy_slowdiff_25"},
    ]
    
    print("Loading Models...")
    models = {}
    for spec in specialists:
        models[spec['name']] = {
            'buy': joblib.load(f"models/router/{spec['name']}_buy.joblib"),
            'sell': joblib.load(f"models/router/{spec['name']}_sell.joblib")
        }
    
    features = models['eurusd_highvel_25']['buy'].feature_name_
    pdf = full_df.to_pandas()
    
    print("Pre-computing Probabilities...")
    for spec in specialists:
        mask = (pdf['pair'] == spec['pair']) & (pdf[spec['regime']] == True)
        if mask.any():
            X = pdf.loc[mask, features].fillna(0)
            pdf.loc[mask, f"prob_buy_{spec['name']}"] = models[spec['name']]['buy'].predict_proba(X)[:, 1]
            pdf.loc[mask, f"prob_sell_{spec['name']}"] = models[spec['name']]['sell'].predict_proba(X)[:, 1]

    all_trades = []
    
    # 3. ROLLING WINDOW
    # Start April 2024
    start_dt = datetime(2024, 4, 1, tzinfo=timezone.utc)
    end_dt = datetime(2026, 1, 1, tzinfo=timezone.utc)
    
    curr_dt = start_dt
    while curr_dt < end_dt:
        calib_start = curr_dt - relativedelta(months=3)
        calib_end = curr_dt
        trade_end = curr_dt + relativedelta(months=1)
        
        calib_df = pdf[(pdf['timestamp'] >= calib_start) & (pdf['timestamp'] < calib_end)]
        active_config = {}
        
        for spec in specialists:
            m_name = spec['name']
            target = spec['target']
            s_cal = calib_df[(calib_df['pair'] == spec['pair']) & (calib_df[spec['regime']] == True)]
            
            best_pnl = 0 # Safety Valve: Must be better than 0
            best_th = 0.99 # Start with "Off"
            
            # Finer Sweep
            for th in np.arange(0.50, 0.60, 0.005):
                pnl = 0
                trades_count = 0
                for side in ['buy', 'sell']:
                    probs = s_cal[f"prob_{side}_{m_name}"]
                    mask = probs > th
                    if mask.any():
                        res = s_cal.loc[mask, f"{side}_label_{target}"]
                        w = (res == 1.0).sum()
                        l = (res == 0.0).sum()
                        t = (res == 2.0).sum()
                        pnl += (w * target - l * target - t * 2)
                        trades_count += len(res)
                
                # Selection Criteria: Highest PnL, Minimum 5 trades
                if pnl > best_pnl and trades_count >= 5:
                    best_pnl = pnl
                    best_th = th
            
            active_config[m_name] = best_th

        # TRADING
        trade_df = pdf[(pdf['timestamp'] >= curr_dt) & (pdf['timestamp'] < trade_end)]
        trade_df = nf.apply_filter(pl.from_pandas(trade_df)).filter(pl.col('news_restricted') == False).to_pandas()
        
        for spec in specialists:
            m_name = spec['name']
            th = active_config[m_name]
            if th >= 0.99: continue # Killed for this month
            
            target = spec['target']
            s_trd = trade_df[(trade_df['pair'] == spec['pair']) & (trade_df[spec['regime']] == True)]
            
            for side in ['buy', 'sell']:
                probs = s_trd[f"prob_{side}_{m_name}"]
                mask = probs > th
                if mask.any():
                    hits = s_trd.loc[mask]
                    for idx in hits.index:
                        lbl = hits.loc[idx, f"{side}_label_{target}"]
                        res = 'WIN' if lbl == 1.0 else ('LOSS' if lbl == 0.0 else 'TIMEOUT')
                        all_trades.append({'Date': curr_dt, 'Model': m_name, 'Target': target, 'Res': res})
        
        curr_dt += relativedelta(months=1)

    # 4. REPORT
    if not all_trades: 
        print("No trades triggered.")
        return
    df_res = pd.DataFrame(all_trades)
    def calc_pnl(row):
        if row['Res'] == 'WIN': return row['Target']
        if row['Res'] == 'LOSS': return -row['Target']
        return -2
    df_res['PnL'] = df_res.apply(calc_pnl, axis=1)
    
    print("\n=== DYNAMIC THRESHOLD BACKTEST V2 (2024-2025) ===")
    annual = df_res.groupby(df_res['Date'].dt.year)['PnL'].agg(['count', 'sum']).rename(columns={'count': 'Trades', 'sum': 'Net BPS'})
    print(annual)
    
if __name__ == "__main__":
    dynamic_threshold_backtest_v2()
