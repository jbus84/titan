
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

def calibration_sweep_h1():
    print("=== H=1 (NEXT BAR) CALIBRATION SWEEP (2025) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # 1. CALCULATE RETURNS (Yields)
    print("Calculating Returns...")
    if 'close' in df.columns:
        df = df.with_columns(
            (pl.col('close').shift(-1) - pl.col('close')).alias('price_diff'),
            ((pl.col("avg_dur_5bps") < 3.3) & (pl.col("avg_dur_3bps") < 2.5)).alias("is_HighVelocity")
        )
    else:
        print("Error: 'close' column missing.")
        return
        
    # 2. FILTER FOR 2025
    start_dt = datetime(2025, 1, 1, tzinfo=timezone.utc)
    end_dt = datetime(2026, 1, 1, tzinfo=timezone.utc)
    
    audit_df = df.filter((pl.col('timestamp') >= start_dt) & (pl.col('timestamp') < end_dt))
    
    # News Filter
    nf = NewsFilter()
    audit_df = nf.apply_filter(audit_df)
    audit_df = audit_df.filter(pl.col('news_restricted') == False)
    
    # H=1 logic: We must close before news? Or does it matter?
    # H=1 is 15m holding. If we filter news, we assume we don't open.
    
    pdf = audit_df.drop_nulls(subset=['price_diff']).to_pandas()
    print(f"Eval Rows: {len(pdf):,}")
    
    # 3. MODELS
    models = [
        {"pair": "EURUSD", "regime": "is_HighVelocity", "name": "eurusd_highvel_h1", "spread": 1.0},
        {"pair": "GBPUSD", "regime": "is_HighVelocity", "name": "gbpusd_highvel_h1", "spread": 1.2},
        {"pair": "USDCAD", "regime": "is_HighVelocity", "name": "usdcad_highvel_h1", "spread": 1.3},
    ]
    
    feature_cols = None
    results = []
    
    for cfg in models:
        pair = cfg['pair']
        model_name = cfg['name']
        spread_bps = cfg['spread']
        spread_price = spread_bps * 0.0001 # approx depending on quote currency, but let's compare in BPS
        
        # Note: 'price_diff' is raw price.
        # To get BPS: price_diff / close * 10000
        
        print(f"\nScanning: {model_name}...")
        
        try:
            clf = joblib.load(f"models/h1/{model_name}.joblib")
        except:
            print(f"  Model {model_name} not found.")
            continue
            
        if feature_cols is None:
            feature_cols = clf.feature_name_
            
        mask = (pdf['pair'] == pair) & (pdf[cfg['regime']] == True)
        subset = pdf.loc[mask].copy()
        
        if len(subset) == 0: continue
        
        X = subset[feature_cols].fillna(0)
        
        # Predict Prob(UP)
        probs = clf.predict_proba(X)[:, 1]
        
        subset['prob_up'] = probs
        # Convert raw price diff to BPS for accurate PnL calc
        subset['ret_bps'] = (subset['price_diff'] / subset['close']) * 10000
        
        # Sweep Thresholds
        best_pnl = -99999
        best_th = 0
        
        # We sweep from 0.50 to 0.60
        # Buy if p > th
        # Sell if p < (1-th) => Sell if p_down > th
        
        for th in np.arange(0.50, 0.60, 0.005):
            # Longs
            long_mask = subset['prob_up'] > th
            long_pnl = 0
            long_trades = long_mask.sum()
            if long_trades > 0:
                # PnL = Return - Spread
                long_pnl = (subset.loc[long_mask, 'ret_bps'] - spread_bps).sum()
                
            # Shorts
            short_mask = subset['prob_up'] < (1 - th)
            short_pnl = 0
            short_trades = short_mask.sum()
            if short_trades > 0:
                # PnL = (-Return) - Spread
                short_pnl = (-subset.loc[short_mask, 'ret_bps'] - spread_bps).sum()
                
            total_pnl = long_pnl + short_pnl
            total_trades = long_trades + short_trades
            avg_pnl = total_pnl / total_trades if total_trades > 0 else 0
            
            # Win Rate (Breakeven)
            # A win is if ret > spread
            # Let's just track PnL for now as that's the bottom line
            
            results.append({
                'Model': model_name,
                'Threshold': th,
                'Trades': total_trades,
                'PnL_BPS': total_pnl,
                'Avg_BPS': avg_pnl
            })
            
            if total_pnl > best_pnl and total_trades > 10:
                best_pnl = total_pnl
                best_th = th
                
        print(f"  Best Threshold: {best_th:.3f} (PnL: {best_pnl:.1f} bps, Trades: {results[-1]['Trades']})")
        
    res_df = pd.DataFrame(results)
    if not res_df.empty:
        print("\n=== OPTIMAL H=1 CALIBRATION ===")
        best_rows = res_df.loc[res_df.groupby("Model")["PnL_BPS"].idxmax()]
        print(best_rows[['Model', 'Threshold', 'Trades', 'Avg_BPS', 'PnL_BPS']])

if __name__ == "__main__":
    calibration_sweep_h1()
