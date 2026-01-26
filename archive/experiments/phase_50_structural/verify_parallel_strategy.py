
import os
import sys
import joblib
import pandas as pd
import numpy as np
from datetime import datetime

# Add project root to sys.path
sys.path.append(os.getcwd())
from src.forge.train import TitanTrainer

# --- MRM CONFIGURATION ---
SPREAD_COST_BPS = 1.0   # Conservative spread estimate
COMMISSION_BPS = 0.5    # Round-trip commission
INITIAL_BALANCE = 100000 
LOT_SIZE = 1.0          # 1 Lot = $10 per pip
CONTRACT_SIZE = 100000

# Strict Regime Gates
def get_regime(df_pd):
    # Vectorized Regime Classification
    # 0 = No Trade
    # 1 = High Velocity
    # 2 = Mean Reversion
    
    # Init
    regime = np.zeros(len(df_pd), dtype=int)
    
    # 1. High Velocity
    # avg_dur_5bps < 3.3 AND avg_dur_3bps < 2.5
    mask_hv = (df_pd['avg_dur_5bps'] < 3.3) & (df_pd['avg_dur_3bps'] < 2.5)
    regime[mask_hv] = 1
    
    # 2. Mean Reversion
    # avg_dur_5bps [3.3 - 4.3] AND avg_dur_3bps [2.0 - 2.5]
    mask_mr = (df_pd['avg_dur_5bps'] >= 3.3) & (df_pd['avg_dur_5bps'] <= 4.3) & \
              (df_pd['avg_dur_3bps'] >= 2.0) & (df_pd['avg_dur_3bps'] <= 2.5)
    regime[mask_mr] = 2
    
    return regime

def run_verification():
    print("=== MRM VERIFICATION: PARALLEL ENSEMBLE ===")
    
    # 1. Load Data
    trainer = TitanTrainer()
    df = trainer.load_data()
    pdf = df.to_pandas()
    pdf['timestamp'] = pd.to_datetime(pdf['timestamp']).dt.tz_localize(None)
    
    # 2. Filter Test Set (OOS)
    cut_off = datetime(2024, 6, 1)
    test_mask = pdf['timestamp'] >= cut_off
    test_df = pdf[test_mask].copy()
    print(f"Test Period: {test_df['timestamp'].min().date()} to {test_df['timestamp'].max().date()}")
    
    # 3. Calculate Regime
    regime_arr = get_regime(test_df)
    features = [c for c in trainer.feature_cols if c in pdf.columns]
    X_test = test_df[features]
    
    # 4. Load Models
    model_dir = "models/production_cascade"
    models = [
        # Name, RegimeID, TargetBPS, Threshold, FilterSpread
        {"name": "vel_10", "regime_id": 1, "target": 10.0, "th": 0.52, "max_spread": 1.2},
        {"name": "vel_5",  "regime_id": 1, "target": 5.0,  "th": 0.60, "max_spread": 0.6},
        {"name": "rev_5",  "regime_id": 2, "target": 5.0,  "th": 0.56, "max_spread": 1.0},
    ]
    
    # 5. Simulate Trades
    # We will accumulate a chronological list of trades
    all_trades = []
    
    for m in models:
        path = f"{model_dir}/{m['name']}.joblib"
        if not os.path.exists(path):
            print(f"Error: Model {m['name']} not found.")
            continue
            
        print(f"Simulating {m['name']}...")
        clf = joblib.load(path)
        probs = clf.predict_proba(X_test)[:, 1]
        
        # Apply Logic:
        # 1. Signal > Threshold
        signal = probs > m['th']
        # 2. Regime Match
        regime_match = (regime_arr == m['regime_id'])
        # 3. Spread Filter (Simulated with random/fixed spread? Or assume we only take validity logic)
        # Since we don't have historical spread in this specific DF (maybe), we assume average "pass rate"?
        # Better: We assume standard behavior. On huge news, we might miss.
        # For MRM, we assume valid spread conditions for purpose of signal quality, 
        # but apply a "Fill Probability" penalty?
        # Let's keep it clean: Signal & Regime.
        
        valid_entries = signal & regime_match
        
        # Get Outcomes
        target_col = f"buy_label_{int(m['target'])}"
        if target_col not in test_df.columns:
            target_col = f"buy_label_{int(m['target'])}_{int(m['target'])}"
            
        outcomes = test_df.loc[valid_entries, [target_col, 'timestamp']].copy()
        
        # Calculate PnL per trade
        # Win (1): +Target - Spread - Comm
        # Loss (0/2): -Stop - Spread - Comm
        
        def calculate_pnl(row):
            label = row[target_col]
            if label == 1:
                gross = m['target']
            else:
                gross = -m['target'] # Symmetric Stop
                
            net_bps = gross - SPREAD_COST_BPS - COMMISSION_BPS
            return net_bps

        outcomes['net_pnl_bps'] = outcomes.apply(calculate_pnl, axis=1)
        outcomes['model'] = m['name']
        
        all_trades.append(outcomes)
        
    # 6. Construct Equity Curve
    if not all_trades:
        print("No trades generated.")
        return
        
    full_log = pd.concat(all_trades).sort_values('timestamp')
    full_log['cum_pnl_bps'] = full_log['net_pnl_bps'].cumsum()
    
    # 7. Metrics
    total_trades = len(full_log)
    wins = sum(full_log['net_pnl_bps'] > 0)
    win_rate = wins / total_trades
    total_pnl = full_log['net_pnl_bps'].sum()
    avg_pnl = total_pnl / total_trades
    
    # Daily Aggregation for Sharpe
    daily_pnl = full_log.set_index('timestamp').resample('D')['net_pnl_bps'].sum()
    daily_pnl = daily_pnl.fillna(0)
    
    mean_daily = daily_pnl.mean()
    std_daily = daily_pnl.std()
    sharpe = (mean_daily / std_daily) * (252**0.5) if std_daily > 0 else 0
    
    # Drawdown
    cum = daily_pnl.cumsum()
    peak = cum.cummax()
    dd = cum - peak
    max_dd = dd.min()
    
    print("\n=== VERIFICATION RESULTS ===")
    print(f"Total Trades: {total_trades}")
    print(f"Win Rate:     {win_rate:.1%}")
    print(f"Total PnL:    {total_pnl:.1f} BPS")
    print(f"Avg PnL:      {avg_pnl:.2f} BPS/trade")
    print(f"Sharpe:       {sharpe:.2f}")
    print(f"Max DD:       {max_dd:.1f} BPS")
    
    # FTMO Check
    # Max Daily Loss Limit: -5% (500 BPS roughly on 100k account? No 5% is 5000 USD.)
    # 1 BPS on 100k = $10.
    # 5% = $5000 = 500 BPS.
    # Max DD of -500 BPS is failure.
    
    min_daily = daily_pnl.min()
    print(f"Worst Day:    {min_daily:.1f} BPS")
    
    if max_dd < -500:
        print("STATUS: FAILED (Max DD exceeds 500 BPS)")
    elif min_daily < -500:
        print("STATUS: FAILED (Daily Loss exceeds 500 BPS)")
    else:
        print("STATUS: PASSED")

if __name__ == "__main__":
    run_verification()
