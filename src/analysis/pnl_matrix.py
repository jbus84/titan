import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

def generate_pnl_matrix():
    print('=== Generating PnL Matrix & Testing Filters ===')
    
    # Configuration
    pairs = [
        ('EUR', 'data/dtw_scan_eur.csv', 'data/aligned_eurusd.parquet'),
        ('JPY', 'data/dtw_scan_jpy.csv', 'data/aligned_usdjpy.parquet'),
        ('Gold', 'data/dtw_regime_scan.csv', 'data/aligned_futures_spot.parquet')
    ]
    
    LAG, EXIT, HOLD, COST = 5.0, 1.0, 30, 1.0
    
    all_trades = []
    
    for name, scan_path, aligned_path in pairs:
        print(f'Processing {name}...')
        scan = pd.read_csv(scan_path)
        aligned = pd.read_parquet(aligned_path)
        scan['timestamp'] = pd.to_datetime(scan['timestamp'], utc=True)
        aligned['timestamp'] = pd.to_datetime(aligned['timestamp'])
        aligned = aligned.sort_values('timestamp').drop_duplicates(subset='timestamp').reset_index(drop=True)
        
        scan = scan.merge(aligned[['timestamp', 'spot_close']], on='timestamp', how='inner')
        
        # --- Vectorized PnL Calculation ---
        # 1. Identify Entry Points
        entries = scan[abs(scan['avg_lag']) >= LAG].copy()
        
        # 2. Map timestamps to aligned indices
        aligned_map = pd.Series(aligned.index, index=aligned['timestamp'])
        entries['entry_idx'] = entries['timestamp'].map(aligned_map)
        
        entry_indices = entries['entry_idx'].values
        entry_prices = entries['spot_close'].values
        lags = entries['avg_lag'].values
        timestamps = entries['timestamp'].values
        
        spot_values = aligned['spot_close'].values
        
        # Merge lag into aligned for exit check
        aligned_lag = aligned.merge(scan[['timestamp', 'avg_lag']], on='timestamp', how='left')
        aligned_lags_arr = aligned_lag['avg_lag'].ffill().fillna(0).values
        
        asset_trades = []
        for j in range(len(entry_indices)):
            idx = int(entry_indices[j])
            entry_px = entry_prices[j]
            if name == 'JPY':
                direction = -1 if lags[j] > 0 else 1
            else:
                direction = 1 if lags[j] > 0 else -1
            
            # Look forward 30 mins
            exit_px = None
            max_idx = min(idx + 30, len(spot_values)-1)
            
            # Check for reversion loop
            for k in range(idx+1, max_idx+1):
                if abs(aligned_lags_arr[k]) < EXIT:
                    exit_px = spot_values[k]
                    break
            
            if exit_px is None:
                exit_px = spot_values[max_idx]
                
            pnl = (exit_px / entry_px - 1) * 10000 * direction
            pnl_net = pnl - COST
            
            ts = pd.Timestamp(timestamps[j])
            
            # Classification
            dow = ts.dayofweek
            h = ts.hour
            m = ts.minute
            
            status = 'TRADE'
            # Week Open (Sun + Mon<2)
            if dow == 6 or (dow==0 and h<2): status = 'SKIP_OPEN'
            # Week Close (Fri>19)
            elif dow == 4 and h>=19: status = 'SKIP_CLOSE'
            # News (13:15-13:45)
            elif h == 13 and (15 <= m <= 45): status = 'SKIP_NEWS'
            
            asset_trades.append({
                'asset': name,
                'dow': dow, # 0=Mon, 6=Sun
                'hour': h,
                'pnl': pnl_net,
                'status': status
            })
            
            if len(all_trades) < 3:
                print(f'DEBUG TRADE {len(all_trades)}: {name} {ts} Lag={lags[j]:.2f} Dir={direction} Entry={entry_px:.4f} Exit={exit_px:.4f} PnL={pnl_net:.2f}')
            
        all_trades.extend(asset_trades)

    df_res = pd.DataFrame(all_trades)
    
    # --- Matrix 1: All Trades (No Filter) ---
    print('\n=== PnL Matrix (ALL TRADES - NO FILTER) ===')
    # Group by DayOfWeek and Hour
    matrix_all = df_res.groupby(['hour', 'dow'])['pnl'].sum().unstack().fillna(0)
    # Map index 0-6 to names
    days = {0:'Mon', 1:'Tue', 2:'Wed', 3:'Thu', 4:'Fri', 5:'Sat', 6:'Sunday'}
    matrix_all.columns = [days.get(c, c) for c in matrix_all.columns]
    
    # Print formatted
    pd.set_option('display.max_rows', 50)
    pd.set_option('display.width', 1000)
    print(matrix_all.round(0))
    
    # --- Filtered Stats ---
    print('\n=== Filtered Strategy Performance ===')
    trade_set = df_res[df_res['status'] == 'TRADE']
    
    print(f'Trades: {len(trade_set)} (filtered) vs {len(df_res)} (raw)')
    print(f'Total PnL: {trade_set["pnl"].sum():.0f} bps')
    
    # Debug Stats
    wins = trade_set[trade_set['pnl'] > 0]
    losses = trade_set[trade_set['pnl'] <= 0]
    wr = len(wins) / len(trade_set)
    print(f'Win Rate: {wr:.1%}')
    print(f'Avg Win: {wins["pnl"].mean():.2f} bps')
    print(f'Avg Loss: {losses["pnl"].mean():.2f} bps')
    
    # Check "skipped" performance (did we save money?)
    skipped = df_res[df_res['status'] != 'TRADE']
    print(f'Skipped PnL (Avoided): {skipped["pnl"].sum():.0f} bps')
    
    # Breakdown of avoided PnL by reason
    print(skipped.groupby('status')['pnl'].sum())

generate_pnl_matrix()
