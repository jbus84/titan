
import polars as pl
import pandas as pd
import numpy as np
import os
import sys

# Add project root
sys.path.append(os.getcwd())
try:
    import src.core.ftmo_config as ftmo_cfg
except ImportError:
    print("Run from root")
    sys.exit(1)

def verify_signal_with_ticks(pair, timestamp, side, tp_bps, sl_bps):
    print(f"=== TICK VERIFICATION: {pair} @ {timestamp} ({side}) ===")
    
    # 1. Load Tick Data
    # Format: 2025-04-04 -> 202504
    month_str = timestamp.strftime("%Y%m")
    tick_path = os.path.join(ftmo_cfg.TICK_ROOT, pair, f"{pair}_{month_str}_ticks.parquet")
    
    if not os.path.exists(tick_path):
        print(f"Tick file missing: {tick_path}")
        return None
        
    ticks = pl.read_parquet(tick_path)
    
    # 2. Slice from signal time + 12 hours (horizon)
    horizon_end = timestamp + pd.Timedelta(hours=12)
    # Ensure timestamp is UTC for search
    ts_utc = timestamp.tz_convert('UTC') if timestamp.tzinfo else timestamp.tz_localize('UTC')
    end_utc = horizon_end.tz_convert('UTC') if horizon_end.tzinfo else horizon_end.tz_localize('UTC')
    
    subset = ticks.filter((pl.col('timestamp') >= ts_utc) & (pl.col('timestamp') <= end_utc))
    
    if len(subset) == 0:
        print("No ticks found in window.")
        return None
        
    # 3. Entry Price
    # Strategy Blueprint: Entry at close of signal bar.
    # In tick data, the first tick >= timestamp is the entry price.
    entry_row = subset.head(1).to_dicts()[0]
    # For BUY: we buy at ASK
    # For SELL: we sell at BID
    entry_price = entry_row['ask'] if side == 'BUY' else entry_row['bid']
    
    tp_price = entry_price * (1 + tp_bps/10000) if side == 'BUY' else entry_price * (1 - tp_bps/10000)
    sl_price = entry_price * (1 - sl_bps/10000) if side == 'BUY' else entry_price * (1 + sl_bps/10000)
    
    print(f"Entry: {entry_price:.5f} | TP: {tp_price:.5f} | SL: {sl_price:.5f}")
    
    # 4. Path Simulation
    for row in subset.iter_rows(named=True):
        t, bid, ask = row['timestamp'], row['bid'], row['ask']
        
        if side == 'BUY':
            # Exit long @ BID
            if bid >= tp_price:
                print(f"WIN @ {t}")
                return 'WIN'
            if bid <= sl_price:
                print(f"LOSS @ {t}")
                return 'LOSS'
        else:
            # Exit short @ ASK
            if ask <= tp_price:
                print(f"WIN @ {t}")
                return 'WIN'
            if ask >= sl_price:
                print(f"LOSS @ {t}")
                return 'LOSS'
                
    print("TIMEOUT")
    return 'TIMEOUT'

if __name__ == "__main__":
    # Test specific mismatch
    # Mismatch at 2025-04-04 06:15:00+00:00 USDJPY: Label=1.0, Sim=0 (RawSim=LOSS)
    ts = pd.to_datetime("2025-04-04 06:15:00").tz_localize("UTC")
    verify_signal_with_ticks("USDJPY", ts, "BUY", 10.0, 10.0)
