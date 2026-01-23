import joblib
import json
import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.forge.train import TitanTrainer
from src.strategy.ftmo_sim import precompute_trade_outcomes

def calibrate_winrate(meta_path):
    print(f"Calibrating Path-Dependent Win Rate for: {meta_path}")
    
    with open(meta_path, 'r') as f:
        meta = json.load(f)
    
    # Load Models and Scaler
    try:
        model_dir = os.path.dirname(meta['buy_path'])
        buy_model = joblib.load(meta['buy_path'])
        sell_model = joblib.load(meta['sell_path'])
        scaler = joblib.load(os.path.join(model_dir, "scaler.joblib"))
    except Exception as e:
        print(f"Error loading models: {e}")
        return

    # Load Data (2024 for calibration, 2025 for final check)
    trainer = TitanTrainer()
    full_df = trainer.load_data()
    
    # We calibrate on 2024 (the hold-out year in training)
    cal_df = full_df.filter(pd.to_datetime(full_df['timestamp']).year == 2024).to_pandas()
    
    X_cal = cal_df[meta['features']].fillna(0)
    X_cal_scaled = scaler.transform(X_cal)
    
    probs_buy = buy_model.predict_proba(X_cal_scaled)[:, 1]
    probs_sell = sell_model.predict_proba(X_cal_scaled)[:, 1]
    
    # Mapping Function
    def get_realized_curve(probs, side):
        candidates = []
        for i, p in enumerate(probs):
            candidates.append({
                'idx': i,
                'time': cal_df.iloc[i]['timestamp'],
                'pair': cal_df.iloc[i]['pair'].lower(),
                'type': side,
                'price': cal_df.iloc[i]['close'],
                'tp': 10.0,
                'sl': 40.0,
                'yyyymm': cal_df.iloc[i]['timestamp'].strftime('%Y%m'),
                'prob': p
            })
        
        # Pre-compute outcomes (includes path dependency)
        outcomes = precompute_trade_outcomes(candidates)
        
        # Calculate Win Rates at different thresholds
        results = []
        for t in np.linspace(0.5, 0.95, 46): # 0.50, 0.51, ... 0.95
            executed = [o for o in outcomes if o['prob'] >= t]
            if not executed:
                results.append((t, 0.0, 0))
                continue
            
            wins = sum(1 for o in executed if o.get('result') == 'WIN')
            wr = wins / len(executed)
            results.append((t, wr, len(executed)))
            
        return results

    print("Analyzing BUY side path dependency...")
    buy_results = get_realized_curve(probs_buy, 'BUY')
    
    print("Analyzing SELL side path dependency...")
    sell_results = get_realized_curve(probs_sell, 'SELL')
    
    # Save Mapping
    mapping = {
        "buy": [{"threshold": r[0], "win_rate": r[1], "count": r[2]} for r in buy_results],
        "sell": [{"threshold": r[0], "win_rate": r[1], "count": r[2]} for r in sell_results]
    }
    
    with open("models/winrate_calibration.json", "w") as f:
        json.dump(mapping, f, indent=2)
    
    print("Calibration mapping saved to models/winrate_calibration.json")
    
    # Find 80% Thresholds
    for side in ['buy', 'sell']:
        best_t = None
        for r in mapping[side]:
            if r['win_rate'] >= 0.80 and r['count'] > 50:
                best_t = r['threshold']
                break
        print(f"Optimal threshold for {side.upper()} (>=80% WR): {best_t if best_t else 'Not Found'}")

if __name__ == "__main__":
    latest_meta = "models/candidates/candidate_2e7db7fd_meta.json"
    calibrate_winrate(latest_meta)
