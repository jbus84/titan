import sys
import os
import glob
import pandas as pd
import polars as pl
import numpy as np
import lightgbm as lgb
from datetime import datetime, timezone

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../analysis')))

from src.analysis from src.core import titan_config as cfg
from src.core from src.core import ftmo_config as ftmo_cfg

def run_signal_generation_2025():
    print("=== Generating FTMO Signals for 2025 (Full Universe: 14 FX Pairs) ===")
    
    # Feature columns expected in the input parquets
    feature_cols = [
        'vol_1h', 'vol_4h', 'vol_24h', 
        'roc_1h', 'roc_4h', 
        'rsi_14', 'dist_sma50', 'dist_sma200',
        'rv_15m', 'range_1h', 'atr_14'
    ]
    
    data_dir = os.path.join(os.path.dirname(__file__), '../../data')
    features_dir = os.path.join(data_dir, 'ml/features_ohlc')
    
    # 1. Load Pre-computed FX Features
    all_dfs = []
    print("Loading Features...")
    feature_files = glob.glob(os.path.join(features_dir, '*.parquet'))
    
    for f in feature_files:
        pair_name = os.path.basename(f).replace('_ohlc.parquet', '')
        if pair_name not in ftmo_cfg.SYMBOLS:
            continue
            
        print(f"Loading {pair_name}...")
        try:
            df = pl.read_parquet(f)
            # Ensure pair column correct
            df = df.with_columns(pl.lit(pair_name).alias('pair'))
            all_dfs.append(df)
        except Exception as e:
            print(f"Failed to load {pair_name}: {e}")

    if not all_dfs:
        print("No valid data loaded! Check data directory and ftmo_config.")
        return

    # Combine all pairs
    full_df = pl.concat(all_dfs, how='diagonal')
    
    # --- TARGET ENGINEERING (Replicating Titan Logic) ---
    print("Calculating missing targets (16-bar horizon)...")
    full_df = full_df.sort(['pair', 'timestamp'])
    
    # 1. Forward High/Low (16 bars approx 4 hours)
    # Fix: remove closed='left' (not supported/needed if we shift correctly)
    # rolling_min(16) at T+16 is min(T+1...T+16). Shift(-16) moves it to T. Correct.
    full_df = full_df.with_columns([
        pl.col('high').rolling_max(window_size=16).shift(-16).over('pair').alias('fwd_high_16'),
        pl.col('low').rolling_min(window_size=16).shift(-16).over('pair').alias('fwd_low_16')
    ])
    
    # 2. Compute Targets in BPS
    full_df = full_df.with_columns([
        ((pl.col('fwd_high_16') - pl.col('close')) / pl.col('close') * 10000).alias('target_max_gain_calc'),
        ((pl.col('fwd_low_16') - pl.col('close')) / pl.col('close') * 10000).alias('target_max_drop_calc')
    ])
    
    # 3. Fill missing targets if column exists, otherwise use calc
    # Note: If target_max_gain exists in parquet, we prefer it? Or overwrite to be safe?
    # Titan WFO calculates it inline in the grep output, suggesting it might assume it needs calc.
    # Let's overwrite/ensure we use the calculated one for consistency.
    full_df = full_df.with_columns([
        pl.col('target_max_gain_calc').alias('target_max_gain'),
        pl.col('target_max_drop_calc').alias('target_max_drop')
    ])
    
    # Drop temp cols
    full_df = full_df.drop(['fwd_high_16', 'fwd_low_16', 'target_max_gain_calc', 'target_max_drop_calc'])
    
    # Filter valid targets (drop NaN at end of series)
    full_df = full_df.filter(pl.col('target_max_gain').is_not_null() & pl.col('target_max_drop').is_not_null())
    

    # Train: < 2025
    # Test: >= 2025 (2025-01-01 UTC)
    test_start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    
    # 3. Split Data
    test_df = full_df.filter(pl.col('timestamp') >= test_start)
    train_df = full_df.filter(pl.col('timestamp') < test_start)
    
    print(f"Total Data: {len(full_df)}")
    print(f"Training Data (pre-2025): {len(train_df)}")
    print(f"Test Data (2025): {len(test_df)}")
    
    if len(train_df) < 1000:
        print("Not enough training data found. Simulating with pre-trained or empty logic? Aborting.")
        return

    # 4. Train Models
    print("Training Models...")
    pdf_train = train_df.to_pandas()
    
    # Check features exist
    valid_features = [f for f in feature_cols if f in pdf_train.columns]
    if not valid_features:
        print("No valid features found in data!")
        return
        
    print(f"Using features: {valid_features}")
    
    X_train = pdf_train[valid_features]
    
    # Targets (Now guaranteed to exist)
    y_buy = (pdf_train['target_max_gain'] >= cfg.BUY_TARGET_BPS).astype(int)
    y_sell = (pdf_train['target_max_drop'] <= cfg.SELL_TARGET_BPS).astype(int)

    print("Training Buy Model...")
    buy_model = lgb.LGBMClassifier(**cfg.LGB_PARAMS)
    buy_model.fit(X_train, y_buy)
    
    print("Training Sell Model...")
    sell_model = lgb.LGBMClassifier(**cfg.LGB_PARAMS)
    sell_model.fit(X_train, y_sell)
    
    # EXPORT MODELS FOR API
    import joblib
    model_dir = os.path.join(os.path.dirname(__file__), '../../models')
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(buy_model, os.path.join(model_dir, 'prod_buy.joblib'))
    joblib.dump(sell_model, os.path.join(model_dir, 'prod_sell.joblib'))
    print(f"Saved Production Models to {model_dir}")
    
    # 5. Predict on 2025 Data
    if len(test_df) == 0:
        print("No test data for 2025!")
        return
        
    print("Generating Predictions (2025)...")
    pdf_test = test_df.to_pandas()
    X_test = pdf_test[valid_features].fillna(0)
    
    prob_buy = buy_model.predict_proba(X_test)[:, 1]
    prob_sell = sell_model.predict_proba(X_test)[:, 1]
    
    pdf_test['prob_buy'] = prob_buy
    pdf_test['prob_sell'] = prob_sell
    
    # 6. Filter Signals
    buy_signals = pdf_test[pdf_test['prob_buy'] >= cfg.BUY_PROB_THRESHOLD].copy()
    buy_signals['side'] = 'BUY'
    buy_signals['prob'] = buy_signals['prob_buy']
    buy_signals['tp_bps'] = cfg.BUY_TP_BPS
    buy_signals['sl_bps'] = cfg.BUY_SL_BPS

    sell_signals = pdf_test[pdf_test['prob_sell'] >= cfg.SELL_PROB_THRESHOLD].copy()
    sell_signals['side'] = 'SELL'
    sell_signals['prob'] = sell_signals['prob_sell']
    sell_signals['tp_bps'] = cfg.SELL_TP_BPS
    sell_signals['sl_bps'] = cfg.SELL_SL_BPS
    
    all_signals = pd.concat([
        buy_signals[['timestamp', 'pair', 'side', 'prob', 'close', 'tp_bps', 'sl_bps', 'vol_1h']],
        sell_signals[['timestamp', 'pair', 'side', 'prob', 'close', 'tp_bps', 'sl_bps', 'vol_1h']]
    ])
    
    # Remove duplicates (e.g. if Buy and Sell trigger, pick highest prob? Or simply drop duplicate timestamps?)
    # We want to avoid opening 2 trades on same bar.
    all_signals = all_signals.sort_values('prob', ascending=False)
    all_signals = all_signals.drop_duplicates(subset=['pair', 'timestamp'], keep='first')
    
    # --- PROD: News Filter Integration ---
    print("Applying News Filter (30 min buffer)...")
    from news_filter import NewsFilter
    nf = NewsFilter()
    
    # Convert Pandas to Polars for efficient filtering (NewsFilter uses Polars optimization)
    # Actually NewsFilter supports Polars.
    pl_signals = pl.from_pandas(all_signals)
    pl_signals = nf.apply_filter(pl_signals)
    
    # Filter
    n_before = len(pl_signals)
    pl_signals = pl_signals.filter(pl.col('news_restricted') == False)
    n_after = len(pl_signals)
    print(f"News Filter dropped {n_before - n_after} signals during High Impact events.")
    
    # Convert back to Pandas for consistency with rest of pipeline? 
    # Or just save from Polars.
    # The pipeline seems to use Pandas for sorting/concat but Parquet is universal.
    
    output_path = os.path.join(os.path.dirname(__file__), 'signals_2025.parquet')
    pl_signals.write_parquet(output_path)
    print(f"Saved {n_after} signals to {output_path}")

if __name__ == "__main__":
    run_signal_generation_2025()
