"""
Batch process additional FX pairs for DTW analysis.
Pairs: AUDUSD (6A), GBPUSD (6B), USDCAD (6C), USDCHF (6S)
"""
import os
import re
import pandas as pd
import numpy as np
import polars as pl
import databento as db
from tqdm import tqdm
from dtaidistance import dtw
from dtaidistance.dtw import warping_path

# Configuration
PAIRS = {
    'aud': {
        'futures_src': '/Users/danielfisher/repositories/fx_graph_gnn/data_store/unzipped/GLBX-20251225-VL9P66EAKR/glbx-mdp3-20241224-20251223.ohlcv-1m.dbn.zst',
        'spot_dir': '/Users/danielfisher/repositories/forex-directional-forecasting/data/tick/AUDUSD',
        'symbol_prefix': '6A'
    },
    'gbp': {
        'futures_src': '/Users/danielfisher/repositories/fx_graph_gnn/data_store/unzipped/GLBX-20251225-QRNCUHNDJ5/glbx-mdp3-20241224-20251223.ohlcv-1m.dbn.zst',
        'spot_dir': '/Users/danielfisher/repositories/forex-directional-forecasting/data/tick/GBPUSD',
        'symbol_prefix': '6B'
    },
    'cad': {
        'futures_src': '/Users/danielfisher/repositories/fx_graph_gnn/data_store/unzipped/GLBX-20251225-XCP989J4D8/glbx-mdp3-20241224-20251223.ohlcv-1m.dbn.zst',
        'spot_dir': '/Users/danielfisher/repositories/forex-directional-forecasting/data/tick/USDCAD',
        'symbol_prefix': '6C'
    },
    'chf': {
        'futures_src': '/Users/danielfisher/repositories/fx_graph_gnn/data_store/unzipped/GLBX-20251225-YYW5QD7YEN/glbx-mdp3-20241224-20251223.ohlcv-1m.dbn.zst',
        'spot_dir': '/Users/danielfisher/repositories/forex-directional-forecasting/data/tick/USDCHF',
        'symbol_prefix': '6S'
    }
}

MONTH_CODES = {
    'F': 1, 'G': 2, 'H': 3, 'J': 4, 'K': 5, 'M': 6,
    'N': 7, 'Q': 8, 'U': 9, 'V': 10, 'X': 11, 'Z': 12
}

def parse_expiry(symbol):
    match = re.search(r'([FGHJKMNQUVXZ])(\d)$', symbol)
    if not match:
        return 999999
    month_char = match.group(1)
    year_digit = int(match.group(2))
    year = 2020 + year_digit
    month = MONTH_CODES.get(month_char, 13)
    return year * 100 + month

def process_futures(pair_name, config):
    print(f"\n=== Processing {pair_name.upper()} Futures ===")
    path = config['futures_src']
    
    if not os.path.exists(path):
        print(f"  ERROR: {path} not found!")
        return None
    
    stored_data = db.DBNStore.from_file(path)
    df = stored_data.to_df().reset_index()
    
    ts_col = 'ts_event' if 'ts_event' in df.columns else df.select_dtypes(include=['datetime64']).columns[0]
    
    # Filter spreads
    original_len = len(df)
    df = df[~df['symbol'].str.contains('-')]
    df = df[df['close'] > 0]
    print(f"  Filtered: {original_len} -> {len(df)}")
    
    # Front contract
    df['expiry_key'] = df['symbol'].apply(parse_expiry)
    df[ts_col] = pd.to_datetime(df[ts_col])
    df = df.sort_values(by=[ts_col, 'expiry_key'])
    deduped = df.drop_duplicates(subset=[ts_col], keep='first')
    print(f"  Deduped: {len(df)} -> {len(deduped)}")
    
    # Resample
    deduped = deduped.set_index(ts_col)
    agg_dict = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
    available_cols = {k: v for k, v in agg_dict.items() if k in deduped.columns}
    df_resampled = deduped.resample('1min').agg(available_cols).dropna()
    df_resampled = df_resampled.reset_index().rename(columns={ts_col: 'timestamp'})
    
    out_path = f"data/{pair_name}_futures.parquet"
    pl.from_pandas(df_resampled).write_parquet(out_path)
    print(f"  Saved: {out_path} ({len(df_resampled)} rows)")
    return out_path

def consolidate_spot(pair_name, config):
    print(f"\n=== Consolidating {pair_name.upper()} Spot ===")
    spot_dir = config['spot_dir']
    
    files = sorted([f for f in os.listdir(spot_dir) if f.endswith('.parquet') and '2025' in f])
    print(f"  Found {len(files)} 2025 files")
    
    if len(files) == 0:
        print(f"  ERROR: No 2025 files found!")
        return None
    
    dfs = []
    for f in files:
        dfs.append(pl.read_parquet(os.path.join(spot_dir, f)))
    
    combined = pl.concat(dfs).sort('timestamp')
    out_path = f"data/{pair_name}_spot_2025.parquet"
    combined.write_parquet(out_path)
    print(f"  Saved: {out_path} ({len(combined)} rows)")
    return out_path

def resample_spot_to_1min(spot_path):
    df = pl.read_parquet(spot_path)
    if 'mid' not in df.columns:
        df = df.with_columns(((pl.col('bid') + pl.col('ask')) / 2).alias('mid'))
    df = df.sort('timestamp')
    df_1m = df.group_by_dynamic('timestamp', every='1m').agg([
        pl.col('mid').first().alias('open'),
        pl.col('mid').max().alias('high'),
        pl.col('mid').min().alias('low'),
        pl.col('mid').last().alias('close'),
        pl.len().alias('tick_volume')
    ])
    return df_1m

def align_pair(pair_name):
    print(f"\n=== Aligning {pair_name.upper()} ===")
    futures_path = f"data/{pair_name}_futures.parquet"
    spot_path = f"data/{pair_name}_spot_2025.parquet"
    
    if not os.path.exists(futures_path) or not os.path.exists(spot_path):
        print(f"  ERROR: Missing files!")
        return None
    
    fut = pl.read_parquet(futures_path)
    fut = fut.select([
        pl.col('timestamp'),
        pl.col('close').alias('futures_close'),
        pl.col('volume').alias('futures_vol')
    ])
    
    spot_1m = resample_spot_to_1min(spot_path)
    spot_1m = spot_1m.select([
        pl.col('timestamp'),
        pl.col('close').alias('spot_close')
    ])
    
    aligned = fut.join(spot_1m, on='timestamp', how='inner').sort('timestamp')
    out_path = f"data/aligned_{pair_name}.parquet"
    aligned.write_parquet(out_path)
    print(f"  Saved: {out_path} ({len(aligned)} rows)")
    return out_path

def run_dtw_scan(pair_name, aligned_path):
    print(f"\n=== DTW Scan: {pair_name.upper()} ===")
    
    df = pl.read_parquet(aligned_path).sort('timestamp')
    timestamps = df['timestamp'].to_list()
    futures = df['futures_close'].to_numpy()
    spots = df['spot_close'].to_numpy()
    
    WINDOW_SIZE = 60
    STRIDE = 30
    
    results = []
    for i in tqdm(range(0, len(df) - WINDOW_SIZE, STRIDE)):
        ts_start = timestamps[i + WINDOW_SIZE - 1]
        chunk_f = futures[i:i + WINDOW_SIZE]
        chunk_s = spots[i:i + WINDOW_SIZE]
        
        min_f, max_f = chunk_f.min(), chunk_f.max()
        min_s, max_s = chunk_s.min(), chunk_s.max()
        
        if (max_f == min_f) or (max_s == min_s):
            continue
        
        norm_f = (chunk_f - min_f) / (max_f - min_f)
        norm_s = (chunk_s - min_s) / (max_s - min_s)
        
        try:
            dist = dtw.distance(norm_f, norm_s)
            path = warping_path(norm_f, norm_s)
            lags = [j - i_idx for (i_idx, j) in path]
            avg_lag = np.mean(lags)
            
            results.append({
                'timestamp': ts_start,
                'dtw_dist': dist,
                'avg_lag': avg_lag,
                'spread_mean': np.mean(chunk_f - chunk_s),
                'vol_f': np.std(chunk_f),
                'vol_s': np.std(chunk_s)
            })
        except:
            continue
    
    res_df = pd.DataFrame(results)
    out_path = f"data/dtw_scan_{pair_name}.csv"
    res_df.to_csv(out_path, index=False)
    print(f"  Saved: {out_path} ({len(res_df)} windows)")
    
    # Stats
    print(f"  Lag Std: {res_df['avg_lag'].std():.2f} mins")
    print(f"  Futures Lead (>2m): {(res_df['avg_lag'] > 2).sum()}")
    print(f"  Spot Lead (<-2m): {(res_df['avg_lag'] < -2).sum()}")
    
    return out_path

def run_backtest(pair_name, aligned_path, scan_path):
    print(f"\n=== Backtest: {pair_name.upper()} ===")
    
    scan = pd.read_csv(scan_path)
    scan['timestamp'] = pd.to_datetime(scan['timestamp']).dt.tz_localize('UTC')
    aligned = pd.read_parquet(aligned_path)
    aligned['timestamp'] = pd.to_datetime(aligned['timestamp'])
    aligned = aligned.sort_values('timestamp').reset_index(drop=True)
    
    LAG_THRESHOLD = 5.0
    EXIT_THRESHOLD = 1.0
    MAX_HOLD = 30
    COST_BPS = 1.0
    
    trades = []
    for idx, row in scan.iterrows():
        ts = row['timestamp']
        lag = row['avg_lag']
        
        if abs(lag) < LAG_THRESHOLD:
            continue
        
        entry_idx = aligned[aligned['timestamp'] >= ts].index
        if len(entry_idx) == 0:
            continue
        entry_idx = entry_idx[0]
        
        entry_price = aligned.loc[entry_idx, 'spot_close']
        direction = 1 if lag > 0 else -1
        exit_price = None
        
        for hold_min in range(1, MAX_HOLD + 1):
            future_idx = entry_idx + hold_min
            if future_idx >= len(aligned):
                break
            future_ts = aligned.loc[future_idx, 'timestamp']
            future_scan = scan[scan['timestamp'] <= future_ts].tail(1)
            if len(future_scan) > 0:
                if abs(future_scan.iloc[0]['avg_lag']) < EXIT_THRESHOLD:
                    exit_price = aligned.loc[future_idx, 'spot_close']
                    break
        
        if exit_price is None:
            final_idx = min(entry_idx + MAX_HOLD, len(aligned) - 1)
            exit_price = aligned.loc[final_idx, 'spot_close']
        
        pnl_gross = (exit_price / entry_price - 1) * 10000 * direction
        pnl_net = pnl_gross - COST_BPS
        trades.append({'pnl_gross': pnl_gross, 'pnl_net': pnl_net})
    
    if len(trades) == 0:
        print("  No trades!")
        return
    
    df = pd.DataFrame(trades)
    wins = df[df['pnl_gross'] > 0]
    
    print(f"  Trades: {len(df)}")
    print(f"  Gross WR: {len(wins)/len(df):.1%}")
    print(f"  Avg Gross: {df['pnl_gross'].mean():.2f} bps")
    print(f"  Total Net: {df['pnl_net'].sum():.0f} bps")
    print(f"  Sharpe: {df['pnl_net'].mean() / df['pnl_net'].std() * np.sqrt(252*24):.2f}")

def main():
    for pair_name, config in PAIRS.items():
        try:
            fut_path = process_futures(pair_name, config)
            if fut_path is None:
                continue
            
            spot_path = consolidate_spot(pair_name, config)
            if spot_path is None:
                continue
            
            aligned_path = align_pair(pair_name)
            if aligned_path is None:
                continue
            
            scan_path = run_dtw_scan(pair_name, aligned_path)
            if scan_path is None:
                continue
            
            run_backtest(pair_name, aligned_path, scan_path)
        except Exception as e:
            print(f"ERROR processing {pair_name}: {e}")
            continue

if __name__ == "__main__":
    main()
