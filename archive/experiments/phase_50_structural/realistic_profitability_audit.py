
import polars as pl
import pandas as pd
import numpy as np
import os
import sys
import joblib
from datetime import timedelta

# Add project root
sys.path.append(os.getcwd())
try:
    import src.core.ftmo_config as ftmo_cfg
    import src.core.titan_config as titan_cfg
    from src.forge.train import TitanTrainer
except ImportError:
    print("Run from root")
    sys.exit(1)

def realistic_profitability_audit():
    print("=== REALISTIC PROFITABILITY AUDIT (High-Fidelity Ticks) ===")
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    # Audit 2024 + 2025 for robust pair stats
    pdf = df.filter(pl.col('timestamp') >= pd.to_datetime("2024-01-01").tz_localize("UTC")).to_pandas()
    
    m_name = "vel_10"
    m_cfg = next((m for m in titan_cfg.MODELS if m['name'] == m_name), None)
    model = joblib.load(os.path.join("models/production_cascade", m_cfg['file']))
    
    # 1. Generate Signals (T=0.55 Sweet Spot)
    feats = model.feature_name_
    probs = model.predict_proba(pdf[feats].fillna(0))[:, 1]
    
    mask = (pdf['avg_dur_5bps'] <= 3.3) & (pdf['avg_dur_3bps'] <= 2.5) & (probs >= 0.55)
    # Applied spread filter during signal generation to be realistic
    pip_val = pdf['pair'].apply(lambda x: 0.01 if 'JPY' in x else 0.0001)
    mask &= (pdf['avg_spread'] / pip_val <= 1.2)
    
    signals = pdf[mask].copy()
    print(f"Total Signals to Audit: {len(signals)}")
    
    # 2. Verify with Ticks (Correct Alignment)
    signals['yyyymm'] = signals['timestamp'].dt.strftime("%Y%m")
    groups = signals.groupby(['pair', 'yyyymm'])
    
    results = []
    
    for (pair, yyyymm), group in groups:
        tick_path = os.path.join(ftmo_cfg.TICK_ROOT, pair, f"{pair}_{yyyymm}_ticks.parquet")
        if not os.path.exists(tick_path): continue
            
        ticks = pl.read_parquet(tick_path)
        if 'ts' in ticks.columns: ticks = ticks.rename({'ts': 'timestamp'})
        ticks = ticks.sort('timestamp')
        
        ts_arr = ticks['timestamp'].to_numpy()
        bid_arr = ticks['bid'].to_numpy()
        ask_arr = ticks['ask'].to_numpy()
        
        for _, sig in group.iterrows():
            entry_time = sig['timestamp'] + timedelta(minutes=15)
            expiry_time = entry_time + timedelta(hours=4)
            
            start_idx = np.searchsorted(ts_arr, np.datetime64(entry_time.replace(tzinfo=None)))
            end_idx = np.searchsorted(ts_arr, np.datetime64(expiry_time.replace(tzinfo=None)))
            
            if start_idx >= len(ts_arr) or start_idx == end_idx: continue
                
            bid_slice = bid_arr[start_idx:end_idx]
            ask_slice = ask_arr[start_idx:end_idx]
            
            # Entry ASK
            entry_price = ask_slice[0]
            tp = entry_price * (1 + 10.0/10000)
            sl = entry_price * (1 - 10.0/10000)
            
            res = 0 # LOSS
            for b in bid_slice:
                 if b >= tp: res = 1; break
                 if b <= sl: res = 0; break
            
            results.append({'pair': pair, 'win': res})
            
    # 3. Analyze Results
    res_df = pd.DataFrame(results)
    stats = res_df.groupby('pair').agg({'win': ['mean', 'count']})
    stats.columns = ['realistic_wr', 'trades']
    
    # Economics
    # 10 BPS target, 10 BPS stop. 0.5 BPS commission already "paid" by entering at Ask/Exit at Bid?
    # Actually, Bid/Ask audit naturally includes SPREAD.
    # Commission (0.5 BPS) must be subtracted from WR pay-out.
    tp, sl = 10.0, 10.0
    comm = 0.5
    
    # Net Profit per Trade = WR * (TP - Comm) - (1-WR) * (SL + Comm)
    stats['net_bps'] = stats['realistic_wr'] * (tp - comm) - (1 - stats['realistic_wr']) * (sl + comm)
    
    # Breakeven WR = (SL + Comm) / (TP + SL)
    # For 10/10 with 0.5 comm: 10.5 / 20 = 52.5%
    stats['breakeven_wr'] = (sl + comm) / (tp + sl)
    stats['safety_margin'] = stats['realistic_wr'] - stats['breakeven_wr']
    
    print("\nREALISTIC PROFITABILITY BY PAIR (Based on Actual Tick Audits):")
    print(stats.sort_values('realistic_wr', ascending=False).to_markdown())
    
    stats.to_csv("models/realistic_profitability_report.csv")

if __name__ == "__main__":
    realistic_profitability_audit()
