import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.getcwd())
from src.analysis.backtest_dtw_limit import run_backtest

def analyze_monthly_consistency():
    print('=== Monthly Portfolio Consistency Analysis ===')
    
    # 1. Get Trades
    trades_eur = run_backtest("data/aligned_eurusd.parquet", "data/dtw_scan_eur.csv", "EUR")
    trades_jpy = run_backtest("data/aligned_usdjpy.parquet", "data/dtw_scan_jpy.csv", "JPY")
    trades_gold = run_backtest("data/aligned_futures_spot.parquet", "data/dtw_regime_scan.csv", "Gold")
    
    df = pd.concat([trades_eur, trades_jpy, trades_gold], ignore_index=True)
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
    
    # 2. Filter Toxic Hours (As per final strategy)
    # Universal: Skip Hour 13
    df_filtered = df[df['timestamp'].dt.hour != 13].copy()
    
    # 3. Apply Circuit Breaker (Stop 5 / Resume 3)
    # We must iterate chronologically to determine which trades are taken
    df_sorted = df_filtered.sort_values('timestamp').reset_index(drop=True)
    pnl_values = df_sorted['pnl_bps'].values
    
    taken_mask = np.zeros(len(pnl_values), dtype=bool)
    is_trading = True
    consecutive_losses = 0
    paper_wins = 0
    
    # Fast loop or vectorized? Loop is fine for 20k trades.
    for i in range(len(pnl_values)):
        pnl = pnl_values[i]
        is_win = pnl > 0
        
        if is_trading:
            taken_mask[i] = True
            if not is_win:
                consecutive_losses += 1
            else:
                consecutive_losses = 0
            
            if consecutive_losses >= 5: # STOP TRIGGER
                is_trading = False
                paper_wins = 0
        else:
            # Paper trading
            taken_mask[i] = False
            if is_win:
                paper_wins += 1
            else:
                paper_wins = 0
            
            if paper_wins >= 3: # RESUME TRIGGER
                is_trading = True
                consecutive_losses = 0
                
    df_final = df_sorted[taken_mask].copy()
    
    # 4. Group by Month
    df_final['Month'] = df_final['timestamp'].dt.to_period('M')
    monthly = df_final.groupby('Month')['pnl_bps'].agg(['sum', 'count', 'mean'])
    monthly.columns = ['Net PnL', 'Trades', 'Avg PnL']
    
    # 4. Calculate Stats
    profitable_months = (monthly['Net PnL'] > 0).sum()
    total_months = len(monthly)
    consistency = profitable_months / total_months
    
    print('\n--- Monthly Performance (Combined Portfolio) ---')
    print(monthly)
    print(f'\nConsistency: {profitable_months}/{total_months} Months ({consistency:.0%})')
    print(f'Typical Month PnL: {monthly["Net PnL"].median():.0f} bps')
    print(f'Worst Month: {monthly["Net PnL"].min():.0f} bps')
    
    # 5. Overfitting Verdict
    print('\n--- Verdict ---')
    if consistency > 0.8:
        print("✅ HIGH CONSISTENCY: Strategy works across different 2025 regimes.")
    else:
        print("⚠️ VOLATILE: Performance varies significantly by month.")

if __name__ == '__main__':
    analyze_monthly_consistency()
