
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

def longitudinal_dynamic_wf():
    print("=== TITAN LONGITUDINAL DYNAMIC WALK-FORWARD (2019-2025) ===")
    print(">>> CONFIG: Annual Retrain + Monthly 6m-Calib + Kill-Switch <<<")
    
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
    
    specialists_cfg = [
        {"pair": "EURGBP", "regime": "is_MeanReversion", "target": 25, "name": "eurgbp_meanrev_25"},
        {"pair": "GBPUSD", "regime": "is_HighVelocity",  "target": 25, "name": "gbpusd_highvel_25"},
        {"pair": "EURUSD", "regime": "is_HighVelocity",  "target": 25, "name": "eurusd_highvel_25"},
        {"pair": "EURUSD", "regime": "is_HighVelocity",  "target": 10, "name": "eurusd_highvel_10"},
        {"pair": "USDJPY", "regime": "is_SlowDiffusion", "target": 10, "name": "usdjpy_slowdiff_10"},
        {"pair": "USDJPY", "regime": "is_SlowDiffusion", "target": 25, "name": "usdjpy_slowdiff_25"},
    ]
    
    features = [c for c in trainer.feature_cols if c in full_df.columns]
    params = {
        'objective': 'multiclass', 'num_class': 3, 'verbosity': -1, 'boosting_type': 'gbdt',
        'n_jobs': -1, 'seed': 42, 'learning_rate': 0.05, 'num_leaves': 16,
        'feature_fraction': 0.7, 'bagging_fraction': 0.7, 'bagging_freq': 5
    }

    all_trades = []
    
    # 2. OUTER LOOP (YEARLY RETRAIN)
    for year in range(2019, 2026):
        train_end = datetime(year, 1, 1, tzinfo=timezone.utc)
        print(f"\n--- TRAINING FOR YEAR {year} (Train < {year}) ---")
        
        train_df = full_df.filter(pl.col('timestamp') < train_end).to_pandas()
        if len(train_df) < 1000:
            print("  Skipping Year: Insufficient history")
            continue
            
        models = {}
        for cfg in specialists_cfg:
            s_train = train_df[(train_df['pair'] == cfg['pair']) & (train_df[cfg['regime']] == True)]
            if len(s_train) < 500: continue
            
            models[cfg['name']] = {}
            for side in ['buy', 'sell']:
                target_col = f"{side}_label_{cfg['target']}"
                y = s_train[target_col].astype(int)
                valid = s_train[target_col].notnull()
                X = s_train.loc[valid, features]
                y = y[valid]
                
                clf = lgb.LGBMClassifier(**params)
                clf.fit(X, y)
                models[cfg['name']][side] = clf

        # 3. INNER LOOP (MONTHLY CALIB & TRADE)
        # Year N starts at Jan 1st.
        # Calibration window for Jan: Jul-Dec of year N-1.
        for month in range(1, 13):
            trade_start = datetime(year, month, 1, tzinfo=timezone.utc)
            trade_end = trade_start + relativedelta(months=1)
            calib_start = trade_start - relativedelta(months=6) # 6-month window
            calib_end = trade_start
            
            print(f"  {year}-{month:02}: Calib on {calib_start.strftime('%Y-%m')}->{calib_end.strftime('%Y-%m')}")
            
            # GET CALIB DATA
            calib_df = full_df.filter((pl.col('timestamp') >= calib_start) & (pl.col('timestamp') < calib_end)).to_pandas()
            if len(calib_df) == 0: continue
            
            # CALIBRATE
            active_th = {}
            for name in models:
                spec = next(s for s in specialists_cfg if s['name'] == name)
                s_cal = calib_df[(calib_df['pair'] == spec['pair']) & (calib_df[spec['regime']] == True)]
                if len(s_cal) < 50:
                    active_th[name] = 0.99 # Out
                    continue
                
                # Pre-predict calib
                X_cal = s_cal[features].fillna(0)
                p_buy = models[name]['buy'].predict_proba(X_cal)[:, 1]
                p_sell = models[name]['sell'].predict_proba(X_cal)[:, 1]
                
                best_pnl = 0
                best_th = 0.99
                for th in np.arange(0.50, 0.60, 0.01): # Faster sweep
                    p_sum = 0
                    t_count = 0
                    for side_idx, side in enumerate(['buy', 'sell']):
                        probs = p_buy if side_idx == 0 else p_sell
                        mask = probs > th
                        if mask.any():
                            res = s_cal.loc[mask, f"{side}_label_{spec['target']}"]
                            p_sum += (res == 1.0).sum() * spec['target'] - (res == 0.0).sum() * spec['target'] - (res == 2.0).sum() * 2
                            t_count += len(res)
                    if p_sum > best_pnl and t_count >= 5:
                        best_pnl = p_sum
                        best_th = th
                active_th[name] = best_th

            # TRADE MONTH
            oos_df = full_df.filter((pl.col('timestamp') >= trade_start) & (pl.col('timestamp') < trade_end))
            oos_df = nf.apply_filter(oos_df)
            oos_df = oos_df.filter(pl.col('news_restricted') == False).to_pandas()
            
            if len(oos_df) == 0: continue
            
            for name in active_th:
                th = active_th[name]
                if th >= 0.99: continue
                
                spec = next(s for s in specialists_cfg if s['name'] == name)
                s_trd = oos_df[(oos_df['pair'] == spec['pair']) & (oos_df[spec['regime']] == True)]
                if len(s_trd) == 0: continue
                
                X_trd = s_trd[features].fillna(0)
                p_buy = models[name]['buy'].predict_proba(X_trd)[:, 1]
                p_sell = models[name]['sell'].predict_proba(X_trd)[:, 1]
                
                for side_idx, side in enumerate(['buy', 'sell']):
                    probs = p_buy if side_idx == 0 else p_sell
                    mask = probs > th
                    if mask.any():
                        hits = s_trd.loc[mask]
                        for i in hits.index:
                            lbl = hits.loc[i, f"{side}_label_{spec['target']}"]
                            res = 'WIN' if lbl == 1.0 else ('LOSS' if lbl == 0.0 else 'TIMEOUT')
                            all_trades.append({'Year': year, 'Month': month, 'Res': res, 'Target': spec['target']})

    # 4. REPORT
    if not all_trades: return
    df = pd.DataFrame(all_trades)
    df['PnL'] = df.apply(lambda r: r['Target'] if r['Res'] == 'WIN' else (-r['Target'] if r['Res'] == 'LOSS' else -2), axis=1)
    
    print("\n=== LONGITUDINAL DYNAMIC WF PNL (2019-2025) ===")
    annual = df.groupby('Year')['PnL'].sum()
    print(annual)
    
    print("\nMonth / Year Matrix:")
    piv = df.pivot_table(index='Month', columns='Year', values='PnL', aggfunc='sum').fillna(0).astype(int)
    print(piv)
    
    df.to_csv("data/audit/longitudinal_dynamic_results.csv", index=False)

if __name__ == "__main__":
    longitudinal_dynamic_wf()
