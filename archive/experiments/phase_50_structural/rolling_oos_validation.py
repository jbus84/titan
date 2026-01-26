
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

def rolling_oos_validation():
    print("=== TITAN WALK-FORWARD VALIDATION (2019-2025) ===")
    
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
    
    # 2. FLEET DEFINITION
    specialists = [
        {"pair": "EURGBP", "regime": "is_MeanReversion", "target": 25, "name": "eurgbp_meanrev_25"},
        {"pair": "GBPUSD", "regime": "is_HighVelocity",  "target": 25, "name": "gbpusd_highvel_25"},
        {"pair": "EURUSD", "regime": "is_HighVelocity",  "target": 25, "name": "eurusd_highvel_25"},
        {"pair": "USDJPY", "regime": "is_SlowDiffusion", "target": 25, "name": "usdjpy_slowdiff_25"},
        {"pair": "USDCAD", "regime": "is_HighVelocity",  "target": 25, "name": "usdcad_highvel_25"},
        {"pair": "EURUSD", "regime": "is_MeanReversion", "target": 25, "name": "eurusd_meanrev_25"},
        {"pair": "GBPUSD", "regime": "is_MeanReversion", "target": 25, "name": "gbpusd_meanrev_25"},
        {"pair": "EURUSD", "regime": "is_HighVelocity",  "target": 10, "name": "eurusd_highvel_10"},
        {"pair": "USDJPY", "regime": "is_SlowDiffusion", "target": 10, "name": "usdjpy_slowdiff_10"},
    ]
    
    features = [c for c in trainer.feature_cols if c in full_df.columns]
    
    params = {
        'objective': 'multiclass',
        'num_class': 3,
        'verbosity': -1,
        'boosting_type': 'gbdt',
        'n_jobs': -1,
        'seed': 42,
        'learning_rate': 0.05,
        'num_leaves': 16, # Conservative
        'feature_fraction': 0.7,
        'bagging_fraction': 0.7,
        'bagging_freq': 5
    }
    
    all_trades = []
    
    # 3. ROLLING LOOP
    for oos_year in range(2019, 2026):
        train_end = datetime(oos_year, 1, 1, tzinfo=timezone.utc)
        oos_end = datetime(oos_year + 1, 1, 1, tzinfo=timezone.utc)
        
        print(f"\n>>> PROCESSING OOS YEAR: {oos_year} (Train < {oos_year}) <<<")
        
        # Split
        train_df = full_df.filter(pl.col('timestamp') < train_end).to_pandas()
        oos_df = full_df.filter((pl.col('timestamp') >= train_end) & (pl.col('timestamp') < oos_end))
        
        # Apply news filter to OOS
        oos_df = nf.apply_filter(oos_df)
        oos_df = oos_df.filter(pl.col('news_restricted') == False).to_pandas()
        
        if len(train_df) == 0 or len(oos_df) == 0:
            print(f"Skipping {oos_year} (Data missing)")
            continue
            
        print(f"  Train Rows: {len(train_df):,}")
        print(f"  OOS Rows:   {len(oos_df):,}")
        
        # TRAIN & PREDICT per specialist
        for spec in specialists:
            print(f"    Specialist: {spec['name']}...")
            
            # Filter Train
            s_train = train_df[(train_df['pair'] == spec['pair']) & (train_df[spec['regime']] == True)]
            if len(s_train) < 500:
                print(f"      Insufficient train data ({len(s_train)}). Skipping.")
                continue
                
            # Filter OOS
            s_oos = oos_df[(oos_df['pair'] == spec['pair']) & (oos_df[spec['regime']] == True)]
            if len(s_oos) == 0:
                continue
                
            X_oos = s_oos[features].fillna(0)
            target_col_buy = f"buy_label_{spec['target']}"
            target_col_sell = f"sell_label_{spec['target']}"
            
            # Sub-loop for Buy/Sell
            for side, target_col in [('buy', target_col_buy), ('sell', target_col_sell)]:
                y_train = s_train[target_col].astype(int)
                valid_idx = s_train[target_col].notnull()
                X_train = s_train.loc[valid_idx, features]
                y_train = y_train[valid_idx]
                
                # Train
                clf = lgb.LGBMClassifier(**params)
                clf.fit(X_train, y_train)
                
                # Predict OOS
                probs = clf.predict_proba(X_oos)[:, 1]
                
                # Stricter fixed threshold for robustness sweep
                threshold = 0.550
                
                mask = probs > threshold
                if mask.sum() > 0:
                    hits = s_oos.loc[mask]
                    for idx in hits.index:
                        lbl = hits.loc[idx, target_col]
                        res = 'WIN' if lbl == 1.0 else ('LOSS' if lbl == 0.0 else 'TIMEOUT')
                        
                        all_trades.append({
                            'Year': oos_year,
                            'Month': hits.loc[idx, 'timestamp'].month,
                            'Pair': spec['pair'],
                            'Side': side.upper(),
                            'Target': spec['target'],
                            'Result': res
                        })

    # 4. REPORTING
    if not all_trades:
        print("No trades generated.")
        return
        
    trades_df = pd.DataFrame(all_trades)
    
    # Calculate PnL BPS
    def calc_pnl(row):
        if row['Result'] == 'WIN': return row['Target']
        if row['Result'] == 'LOSS': return -row['Target']
        return -2 # Timeout
        
    trades_df['PnL'] = trades_df.apply(calc_pnl, axis=1)
    
    print("\n=== ANNUAL PERFORMANCE SUMMARY ===")
    annual = trades_df.groupby('Year')['PnL'].agg(['count', 'sum', 'mean']).rename(columns={'count': 'Trades', 'sum': 'Net BPS', 'mean': 'Avg BPS'})
    # Win Rate
    wr_year = trades_df[trades_df['Result'] != 'TIMEOUT'].groupby('Year')['Result'].apply(lambda x: (x == 'WIN').mean())
    annual['WinRate'] = wr_year.map(lambda x: f"{x:.1%}")
    print(annual)
    
    print("\n=== MONTHLY PNL MATRIX ===")
    monthly = trades_df.pivot_table(index='Month', columns='Year', values='PnL', aggfunc='sum').fillna(0).astype(int)
    print(monthly)
    
    # Save Report
    trades_df.to_csv("data/audit/walkforward_trades_2019_2025.csv", index=False)
    print("\nFull trade log saved to data/audit/walkforward_trades_2019_2025.csv")

if __name__ == "__main__":
    rolling_oos_validation()
