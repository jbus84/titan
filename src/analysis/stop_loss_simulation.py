import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.getcwd())
from src.analysis.backtest_dtw_limit import run_backtest

def run_sl_simulation():
    print('=== Stop Loss Optimization ===')
    
    # Define Assets
    assets = [
        ("Gold", "data/aligned_futures_spot.parquet", "data/dtw_regime_scan.csv"),
        ("EUR", "data/aligned_eurusd.parquet", "data/dtw_scan_eur.csv"),
        ("JPY", "data/aligned_usdjpy.parquet", "data/dtw_scan_jpy.csv")
    ]
    
    # Stop Loss Levels to Test (in BPS)
    SL_LEVELS = [None, 3, 5, 7, 10, 15, 20, 30]
    
    for name, aligned_path, scan_path in assets:
        print(f"\n=== Stop Loss Optimization: {name} ===")
        
        if not os.path.exists(aligned_path):
            print(f"Skipping {name}: Data not found")
            continue
            
        # Run Baseline (Filtered)
        base_trades = run_backtest(aligned_path, scan_path, name)
        if base_trades.empty: continue
        
        # Load Aligned for Price Path
        aligned = pd.read_parquet(aligned_path)
        aligned['timestamp'] = pd.to_datetime(aligned['timestamp'])
        aligned.set_index('timestamp', inplace=True)
        
        summary = []
        
        for sl in SL_LEVELS:
            if sl is None:
                pnl_series = base_trades['pnl_bps']
            else:
                new_pnls = []
                for _, trade in base_trades.iterrows():
                    entry_ts = trade['timestamp']
                    direction = 1 if trade['direction'] == 'LONG' else -1
                    original_pnl = trade['pnl_bps']
                    COST_BPS = 1.0 
                    
                    try:
                        end_ts = entry_ts + pd.Timedelta(minutes=30)
                        # Slice requires sorted index
                        # Assuming aligned is sorted.
                        price_window = aligned.loc[entry_ts:end_ts]
                        if price_window.empty:
                             new_pnls.append(original_pnl)
                             continue
                             
                        price_path = price_window['spot_close'].values
                        entry_price = trade['entry_price']
                        
                        triggered = False
                        
                        if direction == 1: # LONG
                            drop_pcts = (price_path / entry_price - 1) * 10000
                            if np.any(drop_pcts < -sl):
                                new_pnl = -sl - COST_BPS
                                triggered = True
                        else: # SHORT
                            short_pnls = (entry_price / price_path - 1) * 10000
                            if np.any(short_pnls < -sl):
                                new_pnl = -sl - COST_BPS
                                triggered = True
                                
                        if triggered:
                            new_pnls.append(new_pnl)
                        else:
                            new_pnls.append(original_pnl)
                            
                    except Exception:
                        new_pnls.append(original_pnl)
                
                pnl_series = pd.Series(new_pnls)

            # Metrics
            net_pnl = pnl_series.sum()
            avg_pnl = pnl_series.mean()
            cum = pnl_series.cumsum()
            dd = (cum - cum.cummax()).min()
            
            summary.append({
                'SL (bps)': sl if sl else 'None',
                'Net PnL': net_pnl,
                'Max DD': dd,
                'DD Reduct': f"{(1 - dd/summary[0]['Max DD'])*100:.0f}%" if summary else "0%"
            })
            
        print(pd.DataFrame(summary).to_string())

if __name__ == '__main__':
    run_sl_simulation()
