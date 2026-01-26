
import os
import sys
import polars as pl
import pandas as pd
import lightgbm as lgb
import joblib
import numpy as np
from datetime import datetime, timezone
import json

# Add project root
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
    from src.strategy.news_filter import NewsFilter
except ImportError:
    print("Run from root")
    sys.exit(1)

def static_production_backtest():
    print("=== TITAN STATIC BACKTEST: 2025 PRODUCTION CONFIG (2019-2025) ===")
    
    # 1. LOAD CONFIG
    config_path = "models/router/optimal_thresholds_multiscale.json"
    if not os.path.exists(config_path):
        print("Error: Production config not found. Run Phase 29 calibration first.")
        return
        
    with open(config_path, "r") as f:
        prod_config = json.load(f)
        
    trainer = TitanTrainer()
    full_df = trainer.load_data()
    nf = NewsFilter()
    
    # 2. DEFINE REGIMES
    full_df = full_df.with_columns([
        ((pl.col("avg_dur_5bps") < 3.3) & (pl.col("avg_dur_3bps") < 2.5)).alias("is_HighVelocity"),
        ((pl.col("avg_dur_5bps").is_between(3.3, 4.3)) & (pl.col("avg_dur_3bps").is_between(2.0, 2.5))).alias("is_MeanReversion"),
        ((pl.col("avg_dur_5bps") > 7.0) | (pl.col("avg_dur_3bps") > 4.0)).alias("is_StickyChop"),
        ((pl.col("avg_dur_5bps").is_between(5.5, 7.0)) & (pl.col("avg_dur_3bps").is_between(3.0, 3.9))).alias("is_SlowDiffusion"),
    ])
    
    features = [c for c in trainer.feature_cols if c in full_df.columns]
    
    params = {
        'objective': 'multiclass',
        'num_class': 3,
        'learning_rate': 0.05,
        'num_leaves': 16,
        'feature_fraction': 0.7,
        'bagging_fraction': 0.7,
        'bagging_freq': 5
    }
    
    all_trades = []
    
    # 3. ROLLING LOOP (Static Thresholds)
    # We still retrain annually to avoid lookahead on the MODEL weights, 
    # but the GATE (threshold) is fixed to the 2025 "Production" values.
    
    for oos_year in range(2019, 2026):
        train_end = datetime(oos_year, 1, 1, tzinfo=timezone.utc)
        oos_end = datetime(oos_year + 1, 1, 1, tzinfo=timezone.utc)
        
        print(f"\n>>> AUDITING OOS YEAR: {oos_year} (Static Thresholds) <<<")
        
        train_df = full_df.filter(pl.col('timestamp') < train_end).to_pandas()
        oos_df = full_df.filter((pl.col('timestamp') >= train_end) & (pl.col('timestamp') < oos_end))
        oos_df = nf.apply_filter(oos_df)
        oos_df = oos_df.filter(pl.col('news_restricted') == False).to_pandas()
        
        if len(train_df) == 0 or len(oos_df) == 0: continue
        
        for model_name, cfg in prod_config.items():
            # Parse cfg
            # model_name examples: eurusd_highvel_10, gbpusd_highvel_25
            parts = model_name.split('_')
            pair = parts[0].upper()
            regime_short = parts[1] # highvel, meanrev, slowdiff
            target = cfg['target']
            threshold = cfg['threshold']
            
            # Map regime_short to col
            regime_map = {'highvel': 'is_HighVelocity', 'meanrev': 'is_MeanReversion', 'slowdiff': 'is_SlowDiffusion'}
            reg_col = regime_map.get(regime_short)
            
            if not reg_col: continue
            
            s_train = train_df[(train_df['pair'] == pair) & (train_df[reg_col] == True)]
            if len(s_train) < 500: continue
            
            s_oos = oos_df[(oos_df['pair'] == pair) & (oos_df[reg_col] == True)]
            if len(s_oos) == 0: continue
            
            X_oos = s_oos[features].fillna(0)
            
            for side in ['buy', 'sell']:
                target_col = f"{side}_label_{target}"
                y_train = s_train[target_col].astype(int)
                valid_idx = s_train[target_col].notnull()
                X_train = s_train.loc[valid_idx, features]
                y_train = y_train[valid_idx]
                
                # Train
                clf = lgb.LGBMClassifier(**params, verbosity=-1)
                clf.fit(X_train, y_train)
                
                # Predict
                probs = clf.predict_proba(X_oos)[:, 1]
                
                mask = probs > threshold
                if mask.sum() > 0:
                    hits = s_oos.loc[mask]
                    for idx in hits.index:
                        lbl = hits.loc[idx, target_col]
                        res = 'WIN' if lbl == 1.0 else ('LOSS' if lbl == 0.0 else 'TIMEOUT')
                        all_trades.append({'Year': oos_year, 'Pair': pair, 'Model': model_name, 'Target': target, 'Result': res})

    # 4. REPORT
    if not all_trades: return
    df_t = pd.DataFrame(all_trades)
    def calc_pnl(row):
        if row['Result'] == 'WIN': return row['Target']
        if row['Result'] == 'LOSS': return -row['Target']
        return -2
    df_t['PnL'] = df_t.apply(calc_pnl, axis=1)
    
    print("\n=== STATIC PRODUCTION BACKTEST (2019-2025) ===")
    annual = df_t.groupby('Year')['PnL'].agg(['count', 'sum']).rename(columns={'count': 'Trades', 'sum': 'Net BPS'})
    print(annual)
    
if __name__ == "__main__":
    static_production_backtest()
