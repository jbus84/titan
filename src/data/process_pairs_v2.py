"""
Fixed processing for additional FX pairs.
- Strict symbol prefix filtering
- Invert USD-based pairs (CAD, CHF)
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

PAIRS = {
    'aud': {
        'futures_src': '/Users/danielfisher/repositories/fx_graph_gnn/data_store/unzipped/GLBX-20251225-VL9P66EAKR/glbx-mdp3-20241224-20251223.ohlcv-1m.dbn.zst',
        'spot_path': 'data/aud_spot_2025.parquet',
        'symbol_prefix': '6A',
        'invert_spot': False  # AUDUSD - same convention
    },
    'gbp': {
        'futures_src': '/Users/danielfisher/repositories/fx_graph_gnn/data_store/unzipped/GLBX-20251225-QRNCUHNDJ5/glbx-mdp3-20241224-20251223.ohlcv-1m.dbn.zst',
        'spot_path': 'data/gbp_spot_2025.parquet',
        'symbol_prefix': '6B',
        'invert_spot': False  # GBPUSD - same convention
    },
    'cad': {
        'futures_src': '/Users/danielfisher/repositories/fx_graph_gnn/data_store/unzipped/GLBX-20251225-XCP989J4D8/glbx-mdp3-20241224-20251223.ohlcv-1m.dbn.zst',
        'spot_path': 'data/cad_spot_2025.parquet',
        'symbol_prefix': '6C',
        'invert_spot': True  # 6C = CAD/USD, Spot = USD/CAD -> invert spot
    },
    'chf': {
        'futures_src': '/Users/danielfisher/repositories/fx_graph_gnn/data_store/unzipped/GLBX-20251225-YYW5QD7YEN/glbx-mdp3-20241224-20251223.ohlcv-1m.dbn.zst',
        'spot_path': 'data/chf_spot_2025.parquet',
        'symbol_prefix': '6S',
        'invert_spot': True  # 6S = CHF/USD, Spot = USD/CHF -> invert spot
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
    return (2020 + int(match.group(2))) * 100 + MONTH_CODES.get(match.group(1), 13)

def process_futures(pair_name, config):
    print(f"\n=== Processing {pair_name.upper()} Futures ===")
    path = config['futures_src']
    prefix = config['symbol_prefix']
    
    stored = db.DBNStore.from_file(path)
    df = stored.to_df().reset_index()
    ts_col = 'ts_event' if 'ts_event' in df.columns else df.select_dtypes(include=['datetime64']).columns[0]
    
    # STRICT symbol filter
    original = len(df)
    df = df[df['symbol'].str.startswith(prefix)]
    df = df[~df['symbol'].str.contains('-')]
    df = df[df['close'] > 0]
    print(f"  Filtered ({prefix}*): {original} -> {len(df)}")
    
    # Front contract
    df['expiry_key'] = df['symbol'].apply(parse_expiry)
    df[ts_col] = pd.to_datetime(df[ts_col])
    df = df.sort_values(by=[ts_col, 'expiry_key'])
    deduped = df.drop_duplicates(subset=[ts_col], keep='first')
    
    # Resample
    deduped = deduped.set_index(ts_col)
    agg_dict = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
    available = {k: v for k, v in agg_dict.items() if k in deduped.columns}
    resampled = deduped.resample('1min').agg(available).dropna()
    resampled = resampled.reset_index().rename(columns={ts_col: 'timestamp'})
    
    out_path = f'data/{pair_name}_futures_v2.parquet'
    pl.from_pandas(resampled).write_parquet(out_path)
    print(f"  Saved: {out_path} ({len(resampled)} rows)")
    print(f"  Price: {resampled['close'].min():.5f} - {resampled['close'].max():.5f}")
    return out_path

def resample_spot(spot_path, invert):
    df = pl.read_parquet(spot_path)
    if 'mid' not in df.columns:
        df = df.with_columns(((pl.col('bid') + pl.col('ask')) / 2).alias('mid'))
    
    # Invert if needed
    if invert:
        df = df.with_columns((1 / pl.col('mid')).alias('mid'))
    
    df = df.sort('timestamp')
    return df.group_by_dynamic('timestamp', every='1m').agg([
        pl.col('mid').first().alias('open'),
        pl.col('mid').max().alias('high'),
        pl.col('mid').min().alias('low'),
        pl.col('mid').last().alias('close'),
        pl.len().alias('tick_volume')
    ])

def align_pair(pair_name, config):
    print(f"\n=== Aligning {pair_name.upper()} ===")
    futures_path = f'data/{pair_name}_futures_v2.parquet'
    
    fut = pl.read_parquet(futures_path)
    fut = fut.select([
        pl.col('timestamp'),
        pl.col('close').alias('futures_close'),
        pl.col('volume').alias('futures_vol')
    ])
    
    spot_1m = resample_spot(config['spot_path'], config['invert_spot'])
    spot_1m = spot_1m.select([pl.col('timestamp'), pl.col('close').alias('spot_close')])
    
    aligned = fut.join(spot_1m, on='timestamp', how='inner').sort('timestamp')
    out_path = f'data/aligned_{pair_name}_v2.parquet'
    aligned.write_parquet(out_path)
    
    # Sanity check
    ratio = aligned['futures_close'][1000] / aligned['spot_close'][1000]
    print(f"  Saved: {out_path} ({len(aligned)} rows)")
    print(f"  Price ratio (should be ~1.0): {ratio:.4f}")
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
        chunk_f, chunk_s = futures[i:i + WINDOW_SIZE], spots[i:i + WINDOW_SIZE]
        min_f, max_f = chunk_f.min(), chunk_f.max()
        min_s, max_s = chunk_s.min(), chunk_s.max()
        if (max_f == min_f) or (max_s == min_s):
            continue
        norm_f = (chunk_f - min_f) / (max_f - min_f)
        norm_s = (chunk_s - min_s) / (max_s - min_s)
        try:
            dist = dtw.distance(norm_f, norm_s)
            path = warping_path(norm_f, norm_s)
            avg_lag = np.mean([j - i_idx for (i_idx, j) in path])
            results.append({
                'timestamp': ts_start, 'dtw_dist': dist, 'avg_lag': avg_lag,
                'spread_mean': np.mean(chunk_f - chunk_s),
                'vol_f': np.std(chunk_f), 'vol_s': np.std(chunk_s)
            })
        except:
            continue
    
    res_df = pd.DataFrame(results)
    out_path = f'data/dtw_scan_{pair_name}_v2.csv'
    res_df.to_csv(out_path, index=False)
    print(f"  Saved: {out_path} ({len(res_df)} windows)")
    print(f"  Lag Std: {res_df['avg_lag'].std():.2f} mins")
    return out_path

def run_backtest(pair_name, aligned_path, scan_path):
    print(f"\n=== Backtest: {pair_name.upper()} ===")
    scan = pd.read_csv(scan_path)
    scan['timestamp'] = pd.to_datetime(scan['timestamp'], utc=True)
    aligned = pd.read_parquet(aligned_path)
    aligned['timestamp'] = pd.to_datetime(aligned['timestamp'])
    aligned = aligned.sort_values('timestamp').reset_index(drop=True)
    
    LAG_THRESHOLD, EXIT_THRESHOLD, MAX_HOLD, COST_BPS = 5.0, 1.0, 30, 1.0
    trades = []
    
    for _, row in scan.iterrows():
        ts, lag = row['timestamp'], row['avg_lag']
        if abs(lag) < LAG_THRESHOLD:
            continue
        entry_idx = aligned[aligned['timestamp'] >= ts].index
        if len(entry_idx) == 0:
            continue
        entry_idx = entry_idx[0]
        entry_price = aligned.loc[entry_idx, 'spot_close']
        direction = 1 if lag > 0 else -1
        exit_price = None
        for hold in range(1, MAX_HOLD + 1):
            future_idx = entry_idx + hold
            if future_idx >= len(aligned):
                break
            future_ts = aligned.loc[future_idx, 'timestamp']
            future_scan = scan[scan['timestamp'] <= future_ts].tail(1)
            if len(future_scan) > 0 and abs(future_scan.iloc[0]['avg_lag']) < EXIT_THRESHOLD:
                exit_price = aligned.loc[future_idx, 'spot_close']
                break
        if exit_price is None:
            exit_price = aligned.loc[min(entry_idx + MAX_HOLD, len(aligned) - 1), 'spot_close']
        pnl = (exit_price / entry_price - 1) * 10000 * direction
        trades.append({'pnl_gross': pnl, 'pnl_net': pnl - COST_BPS})
    
    if not trades:
        print("  No trades!")
        return
    df = pd.DataFrame(trades)
    wins = df[df['pnl_gross'] > 0]
    print(f"  Trades: {len(df)}")
    print(f"  Gross WR: {len(wins)/len(df):.1%}")
    print(f"  Avg Gross: {df['pnl_gross'].mean():.2f} bps")
    print(f"  Total Net: {df['pnl_net'].sum():.0f} bps")
    sharpe = df['pnl_net'].mean() / df['pnl_net'].std() * np.sqrt(252*24) if df['pnl_net'].std() > 0 else 0
    print(f"  Sharpe: {sharpe:.2f}")

def main():
    for pair_name, config in PAIRS.items():
        try:
            process_futures(pair_name, config)
            align_pair(pair_name, config)
            scan_path = run_dtw_scan(pair_name, f'data/aligned_{pair_name}_v2.parquet')
            run_backtest(pair_name, f'data/aligned_{pair_name}_v2.parquet', scan_path)
        except Exception as e:
            print(f"ERROR {pair_name}: {e}")

if __name__ == "__main__":
    main()
