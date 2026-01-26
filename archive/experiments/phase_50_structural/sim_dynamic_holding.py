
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

def sim_dynamic_holding():
    print("=== DYNAMIC HOLDING SIMULATION (2025) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # 1. CALCULATE RETURNS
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
    # For simulation, we force Close if news is imminent? 
    # Or just filter entry? Let's just track 'news_restricted' col.
    
    pdf = audit_df.drop_nulls(subset=['price_diff']).to_pandas()
    print(f"Eval Rows: {len(pdf):,}")
    
    # 3. MODELS
    models = [
        {"pair": "EURUSD", "regime": "is_HighVelocity", "name": "eurusd_highvel_h1", "spread": 1.0},
        {"pair": "GBPUSD", "regime": "is_HighVelocity", "name": "gbpusd_highvel_h1", "spread": 1.2},
    ]
    
    feature_cols = None
    
    for cfg in models:
        pair = cfg['pair']
        model_name = cfg['name']
        spread_bps = cfg['spread']
        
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
        subset['ret_bps'] = (subset['price_diff'] / subset['close']) * 10000
        
        # SIMULATION LOOP
        # We simulate a single path through time
        # This is strictly sequential
        
        # Grid Search
        entry_thresholds = [0.55, 0.58, 0.60]
        # Exit if prob drops below this (for Longs)
        # i.e. we hold as long as prob > exit_th
        exit_thresholds = [0.50, 0.52, 0.55] 
        
        best_cfg = None
        best_pnl = -99999
        
        print(f"  Running Grid Search (Entry={entry_thresholds}, Exit={exit_thresholds})...")
        
        results = []
        
        for entry_th in entry_thresholds:
            for exit_th in exit_thresholds:
                if exit_th >= entry_th: continue # logical constraint usually, holding req < entry req
                
                # Run Path
                pnl_bps = 0.0
                trades = 0
                state = 'FLAT' # FLAT, LONG, SHORT
                
                # Vectorized simulation is hard with state dependence on previous hold
                # We do iterative for correctness
                
                # Extract arrays for speed
                prob_arr = subset['prob_up'].values
                ret_arr = subset['ret_bps'].values
                news_arr = subset['news_restricted'].values
                
                n = len(prob_arr)
                
                for i in range(n):
                    p = prob_arr[i]
                    r = ret_arr[i]
                    is_news = news_arr[i]
                    
                    if is_news:
                        # Forced Close/No Entry
                        if state != 'FLAT':
                            # Close at end of this bar? Or start? 
                            # If news is restricted, we shouldn't be in.
                            # Assume restricted means "Don't Trade". 
                            # If we were open, we close immediately (pay spread? or assume closed last bar).
                            # Let's assume we close at the OPEN of the restricted bar if we were in.
                            # So no return for this bar, just spread cost if we entered last bar?
                            # Simplify: Forced exit previous bar.
                            state = 'FLAT'
                        continue
                    
                    if state == 'FLAT':
                        # Entry Logic
                        if p > entry_th:
                            state = 'LONG'
                            trades += 1
                            pnl_bps -= spread_bps # Pay spread
                            pnl_bps += r # Capture this bar
                        elif p < (1 - entry_th):
                            state = 'SHORT'
                            trades += 1
                            pnl_bps -= spread_bps
                            pnl_bps -= r
                            
                    elif state == 'LONG':
                        # Exit Logic
                        if p < exit_th:
                            state = 'FLAT'
                            # No return this bar? Or return then close?
                            # Decision is made at START of bar based on signal.
                            # So we close at OPEN. No return from this bar.
                            pass
                        else:
                            # Hold
                            pnl_bps += r
                            
                    elif state == 'SHORT':
                        # Exit Logic
                        if p > (1 - exit_th):
                            state = 'FLAT'
                            pass
                        else:
                            # Hold
                            pnl_bps -= r
                
                avg_bps = pnl_bps / trades if trades > 0 else 0
                
                results.append({
                    'Entry': entry_th,
                    'Exit': exit_th,
                    'Trades': trades,
                    'PnL': pnl_bps,
                    'Avg_BPS': avg_bps
                })
                
        # Best
        res_df = pd.DataFrame(results).sort_values('PnL', ascending=False)
        top = res_df.iloc[0]
        print(f"  Best Config: Entry>{top['Entry']}, Exit<{top['Exit']}")
        print(f"    Traits: {int(top['Trades'])} Trades, {top['PnL']:.1f} Net BPS, {top['Avg_BPS']:.2f} per Trade")
        
        # Calculate Avg Duration for best config
        # (Re-run locally or infer? Just print main stats)

if __name__ == "__main__":
    sim_dynamic_holding()
