
import os
import sys
import polars as pl
import pandas as pd
import lightgbm as lgb
import joblib
import numpy as np
import json
from datetime import datetime, timezone

# Add project root to sys.path
sys.path.append(os.getcwd())
try:
    from src.forge.train import TitanTrainer
    from src.strategy.news_filter import NewsFilter
except ImportError:
    print("Run from root")
    sys.exit(1)

def run_wfo():
    print("=== TITAN STRUCTURAL WALK-FORWARD OPTIMIZATION (2019-2025) ===")
    print("Method: Expanding Window (Train starts 2018, expands yearly)")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # 1. DEFINE REGIMES & LABELS
    # 1. DEFINE REGIMES (CAUSAL PATCH)
    print("Applying Regime Logic (Causal Volatility Term Structure)...")
    # vol_term_structure = rv_15m / vol_4h
    # vol_acceleration = rv_15m / vol_1h
    
    df = df.with_columns([
        # High Velocity: Current Vol is > 20% higher than 4h average AND accelerating
        ((pl.col("vol_term_structure") > 1.20) & (pl.col("vol_acceleration") > 1.0)).alias("is_HighVelocity"),
        
        # Mean Reversion: Vol is shifting from High to Normal, or is stable High
        ((pl.col("vol_term_structure").is_between(0.8, 1.20)) & (pl.col("efficiency_ratio_2h") < 0.4)).alias("is_MeanReversion"),
        
        # Slow Diffusion: Low Relative Volatility but clean trend
        ((pl.col("vol_term_structure") < 0.8) & (pl.col("efficiency_ratio_2h") > 0.5)).alias("is_SlowDiffusion"),
        
        # Sticky Chop: Low Volatility + Low Efficiency
        ((pl.col("vol_term_structure") < 0.8) & (pl.col("efficiency_ratio_2h") <= 0.5)).alias("is_StickyChop"),
    ])
    
    labels_df = pl.read_parquet("data/processed/structural_labels.parquet")
    df = df.join(labels_df, on=["pair", "timestamp"], how="left")
    
    pdf = df.to_pandas()
    
    # 2. DEFINITION: The Core Production Fleet
    # (Pair, Regime, Horizon, Name)
    fleet_specs = [
        ("EURGBP", "is_MeanReversion", 25, "eurgbp_meanrev_st25"),
        ("GBPUSD", "is_HighVelocity",  25, "gbpusd_highvel_st25"),
        ("EURUSD", "is_HighVelocity",  25, "eurusd_highvel_st25"),
        ("USDJPY", "is_SlowDiffusion", 25, "usdjpy_slowdiff_st25"),
        ("USDCAD", "is_HighVelocity",  25, "usdcad_highvel_st25"),
        ("EURUSD", "is_HighVelocity",  10, "eurusd_highvel_st10"),
        ("USDJPY", "is_SlowDiffusion", 10, "usdjpy_slowdiff_st10"),
    ]
    
    # Model Params (Production Standard)
    params = {
        'objective': 'multiclass', 'num_class': 3, 'verbosity': -1, 'boosting_type': 'gbdt',
        'n_jobs': -1, 'seed': 42, 'learning_rate': 0.05, 'num_leaves': 20,
        'feature_fraction': 0.7, 'bagging_fraction': 0.7, 'bagging_freq': 5
    }
    
    features = [c for c in trainer.feature_cols if c in pdf.columns]
    
    # 3. WFO LOOP
    years = [2019, 2020, 2021, 2022, 2023, 2024, 2025]
    results_history = []
    
    for test_year in years:
        train_start_dt = datetime(2018, 1, 1, tzinfo=timezone.utc)
        test_start_dt = datetime(test_year, 1, 1, tzinfo=timezone.utc)
        test_end_dt = datetime(test_year + 1, 1, 1, tzinfo=timezone.utc)
        
        print(f"\n>>> ITERATION: Test Year {test_year} <<<")
        print(f"  Train Period: 2018-01-01 to {test_start_dt.date()}")
        print(f"  Test Period:  {test_start_dt.date()} to {test_end_dt.date()}")
        
        # SLICE DATA
        train_subset = pdf[pdf['timestamp'] < test_start_dt]
        test_subset = pdf[(pdf['timestamp'] >= test_start_dt) & (pdf['timestamp'] < test_end_dt)].copy()
        
        if len(test_subset) == 0:
            print("  No test data found. Stopping.")
            break
            
        print(f"  Training on {len(train_subset):,} rows...")
        
        # TRAIN FLEET
        iteration_models = {}
        
        for pair, regime, N, name in fleet_specs:
            # print(f"    Training {name}...")
            # Filter Training Data for Specialist
            spec_train = train_subset[(train_subset['pair'] == pair) & (train_subset[regime] == True)]
            
            if len(spec_train) < 200:
                # print(f"      Skipping (Insufficient Data: {len(spec_train)})")
                continue
                
            X_spec = spec_train[features].fillna(0)
            
            target_buy = f"buy_label_st{N}"
            target_sell = f"sell_label_st{N}"
            
            # Buy Model
            valid_b = spec_train[target_buy].notnull()
            clf_buy = lgb.LGBMClassifier(**params)
            clf_buy.fit(X_spec[valid_b], spec_train.loc[valid_b, target_buy].astype(int))
            
            # Sell Model
            valid_s = spec_train[target_sell].notnull()
            clf_sell = lgb.LGBMClassifier(**params)
            clf_sell.fit(X_spec[valid_s], spec_train.loc[valid_s, target_sell].astype(int))
            
            iteration_models[name] = {'buy': clf_buy, 'sell': clf_sell}
            
        # TEST FLEET
        print(f"  Testing on {len(test_subset):,} rows...")
        
        # News Filter (Strict Production Logic)
        nf = NewsFilter()
        nf_df = pl.from_pandas(test_subset)
        nf_df = nf.apply_filter(nf_df)
        test_subset = nf_df.filter(pl.col('news_restricted') == False).to_pandas()
        
        X_test = test_subset[features].fillna(0)
        
        trades = []
        
        for pair, regime, N, name in fleet_specs:
            if name not in iteration_models: continue
            
            # Predict
            prob_buy = iteration_models[name]['buy'].predict_proba(X_test)[:, 1]
            prob_sell = iteration_models[name]['sell'].predict_proba(X_test)[:, 1]
            
            # Gating
            th_base = 0.50 # Base threshold for WFO (simplification vs optimized per year)
            if N == 25 and pair == 'GBPUSD': th_base = 0.52 # Keep the GBP nudge? Let's use 0.52 to be fair to production
            
            mask_buy = (test_subset['pair'] == pair) & (test_subset[regime] == True) & (prob_buy > th_base)
            mask_sell = (test_subset['pair'] == pair) & (test_subset[regime] == True) & (prob_sell > th_base)
            
            # Execute
            if mask_buy.any():
                t = test_subset[mask_buy]
                tgt_col = f"target_up_{N}"
                lbl_col = f"buy_label_st{N}"
                
                # Conversion
                price_mult = 1/150.0 if "JPY" in pair else 1.0
                
                for _, r in t.iterrows():
                    res = r[lbl_col]
                    bps = r[tgt_col] * price_mult * 10000
                    to_bps = r[f"buy_to_bps_st{N}"]
                    trades.append({'Year': test_year, 'Model': name, 'Side': 'Buy', 'Result': res, 'BPS': bps, 'TO_BPS': to_bps})
            
            if mask_sell.any():
                t = test_subset[mask_sell]
                tgt_col = f"target_dn_{N}"
                lbl_col = f"sell_label_st{N}"
                
                price_mult = 1/150.0 if "JPY" in pair else 1.0
                
                for _, r in t.iterrows():
                    res = r[lbl_col]
                    bps = r[tgt_col] * price_mult * 10000
                    to_bps = r[f"sell_to_bps_st{N}"]
                    trades.append({'Year': test_year, 'Model': name, 'Side': 'Sell', 'Result': res, 'BPS': bps, 'TO_BPS': to_bps})

        # AGGREGATE STATS
        iter_df = pd.DataFrame(trades)
        if len(iter_df) > 0:
            wins = (iter_df['Result'] == 1).sum()
            losses = (iter_df['Result'] == 0).sum()
            timeouts = (iter_df['Result'] == 2).sum()
            
            # PnL Calc
            net_bps = 0
            for _, r in iter_df.iterrows():
                if r['Result'] == 1: net_bps += r['BPS']
                elif r['Result'] == 0: net_bps -= r['BPS']
                else: net_bps += r['TO_BPS']
                
            print(f"  [RESULT 20{test_year-2000}]: WR={wins/(wins+losses):.1%} | Trades={len(iter_df)} | Net={net_bps:,.0f} BPS")
            
            results_history.append({
                'Year': test_year,
                'Trades': len(iter_df),
                'WinRate': wins/(wins+losses) if (wins+losses)>0 else 0,
                'NetBPS': net_bps,
                'PPTrade': net_bps/len(iter_df)
            })
        else:
            print("  [RESULT]: No trades.")
            
    print("\n=== FINAL WFO SUMMARY (2019-2025) ===")
    res_table = pd.DataFrame(results_history)
    print(res_table)
    print(f"\nTotal Net Alpha: {res_table['NetBPS'].sum():,.0f} BPS")
    print(f"Average Annual BPS: {res_table['NetBPS'].mean():,.0f} BPS")

if __name__ == "__main__":
    run_wfo()
