import pandas as pd
import numpy as np
import sys
import os

# Add src to path to import backtest module
sys.path.append(os.getcwd())
from src.analysis.backtest_dtw_limit import run_backtest

def generate_verified_matrix():
    print('=== Generating Verified PnL Matrix (Using Trusted Backtest Logic) ===')
    
    # 1. Run backtests and collect trades
    trades_eur = run_backtest("data/aligned_eurusd.parquet", "data/dtw_scan_eur.csv", "EUR")
    trades_jpy = run_backtest("data/aligned_usdjpy.parquet", "data/dtw_scan_jpy.csv", "JPY")
    trades_gold = run_backtest("data/aligned_futures_spot.parquet", "data/dtw_regime_scan.csv", "Gold")
    
    # 2. Add asset labels
    trades_eur['asset'] = 'EUR'
    trades_jpy['asset'] = 'JPY'
    trades_gold['asset'] = 'Gold'
    
    # 3. Concatenate
    df = pd.concat([trades_eur, trades_jpy, trades_gold], ignore_index=True)
    
    # 4. Helper Columns
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
    df['hour'] = df['timestamp'].dt.hour
    df['dow'] = df['timestamp'].dt.dayofweek
    df['minute'] = df['timestamp'].dt.minute
    
    # 5. Generate Matrix
    print('\n=== PnL Matrix (ALL TRADES - RAW) ===')
    matrix = df.groupby(['hour', 'dow'])['pnl_bps'].sum().unstack().fillna(0)
    days = {0:'Mon', 1:'Tue', 2:'Wed', 3:'Thu', 4:'Fri', 5:'Sat', 6:'Sunday'}
    matrix.columns = [days.get(c, c) for c in matrix.columns]
    
    pd.set_option('display.max_rows', 50)
    pd.set_option('display.width', 1000)
    print(matrix.round(0))
    
    # 6. Test User Filters
    print('\n=== Testing Granular Filters ===')
    
    def apply_filters(row):
        h = row['hour']
        m = row['minute']
        d = row['dow']
        
        # News Buffer (13:15 - 13:45 UTC)
        if h == 13 and (15 <= m <= 45):
            return 'SKIP_NEWS'
            
        # Week Open (Sun + Mon < 2)
        if d == 6 or (d == 0 and h < 2):
            return 'SKIP_OPEN'
            
        # Week Close (Fri > 19)
        if d == 4 and h >= 19:
            return 'SKIP_CLOSE'
            
        return 'TRADE'
        
    df['status'] = df.apply(apply_filters, axis=1)
    
    print(f'Total Trades: {len(df)}')
    print(f'Total PnL (Raw): {df["pnl_bps"].sum():.0f} bps')
    
    trade_set = df[df['status'] == 'TRADE']
    print(f'Filtered PnL (News+Open Filters): {trade_set["pnl_bps"].sum():.0f} bps')
    
    skipped = df[df['status'] != 'TRADE']
    print('\nSkipped PnL by Reason (Negative = saved loss):')
    print(skipped.groupby('status')['pnl_bps'].sum().round(0))
    
    # What if we KEEP Friday Close?
    # ie. Apply all filters EXCEPT SKIP_CLOSE
    status_counts = df.groupby('status')['pnl_bps'].sum()
    close_pnl = status_counts.get('SKIP_CLOSE', 0)
    open_pnl = status_counts.get('SKIP_OPEN', 0)
    news_pnl = status_counts.get('SKIP_NEWS', 0)
    
    print('\nVerdict:')
    if news_pnl < 0: print(f'✅ News Buffer saved {-news_pnl:.0f} bps')
    else: print(f'❌ News Buffer cost {news_pnl:.0f} bps profit')
    
    if open_pnl < 0: print(f'✅ Week Open Filter saved {-open_pnl:.0f} bps')
    else: print(f'❌ Week Open Filter cost {open_pnl:.0f} bps profit')
    
    if close_pnl < 0: print(f'✅ Week Close Filter saved {-close_pnl:.0f} bps')
    else: print(f'❌ Week Close Filter cost {close_pnl:.0f} bps profit (KEEP TRADING)')

if __name__ == '__main__':
    generate_verified_matrix()
