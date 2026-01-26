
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

def run_sweep(full_pdf, window_months, specialists, features, nf):
    all_trades = []
    
    # Start after window_months of OOS
    # Earliest OOS is Jan 2024.
    start_dt = datetime(2024, 1, 1, tzinfo=timezone.utc) + relativedelta(months=window_months)
    end_dt = datetime(2026, 1, 1, tzinfo=timezone.utc)
    
    curr_dt = start_dt
    while curr_dt < end_dt:
        calib_start = curr_dt - relativedelta(months=window_months)
        calib_end = curr_dt
        trade_end = curr_dt + relativedelta(months=1)
        
        calib_df = full_pdf[(full_pdf['timestamp'] >= calib_start) & (full_pdf['timestamp'] < calib_end)]
        active_config = {}
        
        for spec in specialists:
            m_name = spec['name']
            target = spec['target']
            s_cal = calib_df[(calib_df['pair'] == spec['pair']) & (calib_df[spec['regime']] == True)]
            
            best_pnl = 0
            best_th = 0.99
            
            for th in np.arange(0.50, 0.60, 0.005):
                p_sum = 0
                t_count = 0
                for side in ['buy', 'sell']:
                    probs = s_cal[f"prob_{side}_{m_name}"]
                    mask = probs > th
                    if mask.any():
                        res = s_cal.loc[mask, f"{side}_label_{target}"]
                        w = (res == 1.0).sum()
                        l = (res == 0.0).sum()
                        t = (res == 2.0).sum()
                        p_sum += (w * target - l * target - t * 2)
                        t_count += len(res)
                
                if p_sum > best_pnl and t_count >= 5:
                    best_pnl = p_sum
                    best_th = th
            
            active_config[m_name] = best_th

        # TRADING
        trade_df = full_pdf[(full_pdf['timestamp'] >= curr_dt) & (full_pdf['timestamp'] < trade_end)]
        trade_df_pl = pl.from_pandas(trade_df)
        trade_df_pl = nf.apply_filter(trade_df_pl).filter(pl.col('news_restricted') == False)
        trade_df = trade_df_pl.to_pandas()
        
        for spec in specialists:
            m_name = spec['name']
            th = active_config[m_name]
            if th >= 0.99: continue
            
            target = spec['target']
            s_trd = trade_df[(trade_df['pair'] == spec['pair']) & (trade_df[spec['regime']] == True)]
            
            for side in ['buy', 'sell']:
                probs = s_trd[f"prob_{side}_{m_name}"]
                mask = probs > th
                if mask.any():
                    hits = s_trd.loc[mask]
                    for idx in hits.index:
                        lbl = hits.loc[idx, f"{side}_label_{target}"]
                        all_trades.append({
                            'Window': window_months,
                            'Date': curr_dt,
                            'Target': target,
                            'Res': 'WIN' if lbl == 1.0 else ('LOSS' if lbl == 0.0 else 'TIMEOUT')
                        })
        
        curr_dt += relativedelta(months=1)
    
    if not all_trades: return 0
    df_res = pd.DataFrame(all_trades)
    df_res['PnL'] = df_res.apply(lambda r: r['Target'] if r['Res'] == 'WIN' else (-r['Target'] if r['Res'] == 'LOSS' else -2), axis=1)
    return df_res['PnL'].sum()

def main():
    print("=== WINDOW LENGTH OPTIMIZATION SWEEP ===")
    trainer = TitanTrainer()
    full_df = trainer.load_data()
    nf = NewsFilter()
    
    full_df = full_df.with_columns([
        ((pl.col("avg_dur_5bps") < 3.3) & (pl.col("avg_dur_3bps") < 2.5)).alias("is_HighVelocity"),
        ((pl.col("avg_dur_5bps").is_between(3.3, 4.3)) & (pl.col("avg_dur_3bps").is_between(2.0, 2.5))).alias("is_MeanReversion"),
        ((pl.col("avg_dur_5bps") > 7.0) | (pl.col("avg_dur_3bps") > 4.0)).alias("is_StickyChop"),
        ((pl.col("avg_dur_5bps").is_between(5.5, 7.0)) & (pl.col("avg_dur_3bps").is_between(3.0, 3.9))).alias("is_SlowDiffusion"),
    ])
    
    specialists = [
        {"pair": "EURGBP", "regime": "is_MeanReversion", "target": 25, "name": "eurgbp_meanrev_25"},
        {"pair": "GBPUSD", "regime": "is_HighVelocity",  "target": 25, "name": "gbpusd_highvel_25"},
        {"pair": "EURUSD", "regime": "is_HighVelocity",  "target": 25, "name": "eurusd_highvel_25"},
        {"pair": "EURUSD", "regime": "is_HighVelocity",  "target": 10, "name": "eurusd_highvel_10"},
        {"pair": "USDJPY", "regime": "is_SlowDiffusion", "target": 10, "name": "usdjpy_slowdiff_10"},
        {"pair": "USDJPY", "regime": "is_SlowDiffusion", "target": 25, "name": "usdjpy_slowdiff_25"},
    ]
    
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

    results = []
    for w in [1, 2, 3, 6, 12]:
        print(f"\nEvaluating Window: {w} Months...")
        net_bps = run_sweep(pdf, w, specialists, features, nf)
        print(f"Result for {w} Months: {net_bps} BPS")
        results.append({'Window': w, 'NetBPS': net_bps})
        
    print("\n=== FINAL SWEEP RESULTS ===")
    print(pd.DataFrame(results))

if __name__ == "__main__":
    main()
