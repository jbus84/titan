import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.getcwd())
from src.analysis.backtest_dtw_limit import run_backtest

def analyze_streaks():
    print('=== Trade Streak & Circuit Breaker Analysis ===')
    
    # 1. Get Trades (Trusted Logic)
    trades_eur = run_backtest("data/aligned_eurusd.parquet", "data/dtw_scan_eur.csv", "EUR")
    trades_jpy = run_backtest("data/aligned_usdjpy.parquet", "data/dtw_scan_jpy.csv", "JPY")
    trades_gold = run_backtest("data/aligned_futures_spot.parquet", "data/dtw_regime_scan.csv", "Gold")
    
    # Combine into Portfolio
    df = pd.concat([trades_eur, trades_jpy, trades_gold], ignore_index=True)
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    # 2. Analyze Raw Streaks
    df['win'] = df['pnl_bps'] > 0
    df['streak_id'] = (df['win'] != df['win'].shift()).cumsum()
    # Streaks: size of each consecutive group
    streak_counts = df.groupby(['streak_id', 'win']).size().reset_index(name='count')
    losing_streaks = streak_counts[streak_counts['win'] == False]['count']
    winning_streaks = streak_counts[streak_counts['win'] == True]['count']
    
    print('\n--- Streak Statistics ---')
    print(f'Max Losing Streak: {losing_streaks.max()} trades')
    print(f'Max Winning Streak: {winning_streaks.max()} trades')
    print(f'Avg Losing Streak: {losing_streaks.mean():.2f} trades')
    
    # 3. Simulate Circuit Breaker
    # Rule: Stop after N losses. Resume after M paper wins.
    
    LOSS_TRIGGERS = [3, 5, 8, 10]
    RESUME_TRIGGERS = [1, 2, 3]
    
    results = []
    
    print('\n--- Circuit Breaker Simulation ---')
    print(f'Baseline PnL: {df["pnl_bps"].sum():.0f} bps')
    
    for stop_n in LOSS_TRIGGERS:
        for resume_m in RESUME_TRIGGERS:
            
            # Drawdown Tracking
            balance = 0
            peak_balance = 0
            max_dd = 0
            
            is_trading = True
            consecutive_losses = 0
            paper_wins = 0
            skipped_pnl = 0
            trades_taken = 0
            
            # Reset streak logic
            # We need to iterate chronologically
            for pnl in df['pnl_bps'].values:
                is_win = pnl > 0
                
                # Update State Machine
                if is_trading:
                    balance += pnl
                    trades_taken += 1
                    
                    # Update DD
                    if balance > peak_balance:
                        peak_balance = balance
                    current_dd = balance - peak_balance
                    if current_dd < max_dd:
                        max_dd = current_dd
                    
                    if not is_win:
                        consecutive_losses += 1
                    else:
                        consecutive_losses = 0
                        
                    # Check Trigger
                    if consecutive_losses >= stop_n:
                        is_trading = False
                        paper_wins = 0 # Reset paper counter
                        
                else:
                    # Paper Trading Mode
                    skipped_pnl += pnl
                    
                    if is_win:
                        paper_wins += 1
                    else:
                        paper_wins = 0 # Strict consecutive wins to resume? 
                        
                    if paper_wins >= resume_m:
                        is_trading = True
                        consecutive_losses = 0
            
            results.append({
                'Stop After': stop_n,
                'Resume After': resume_m,
                'Net PnL': balance,
                'Max DD': max_dd,
                'Trades': trades_taken,
                'Skipped PnL': skipped_pnl
            })
            
    res_df = pd.DataFrame(results)
    res_df['Diff vs Base'] = res_df['Net PnL'] - df['pnl_bps'].sum()
    
    print(res_df.sort_values('Net PnL', ascending=False).to_string(index=False))
    
    # 4. Global Autocorrelation
    # Do trades clustered in time show autocorrelation?
    df['prev_pnl'] = df['pnl_bps'].shift(1)
    corr = df[['pnl_bps', 'prev_pnl']].corr().iloc[0,1]
    print(f'\n1-Lag Autocorrelation of PnL: {corr:.4f}')

if __name__ == '__main__':
    analyze_streaks()
