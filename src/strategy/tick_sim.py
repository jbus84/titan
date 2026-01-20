import polars as pl
import pandas as pd
import numpy as np
import os
import glob
from datetime import datetime, timedelta, timezone
import heapdict
from collections import deque
import sys

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../analysis')))

from src.core import ftmo_config as cfg

class FTMOAccount:
    def __init__(self):
        self.balance = cfg.INITIAL_BALANCE
        self.equity = cfg.INITIAL_BALANCE
        self.daily_start_equity = cfg.INITIAL_BALANCE
        self.max_loss_hit = False
        self.daily_loss_hit = False
        self.closed_pnl = 0.0
        self.peak_equity = cfg.INITIAL_BALANCE
        
        self.history = [] # For equity curve
        self.trades = []
        
        # Risk State
        self.open_lots_per_pair = {}
        self.net_exposure_by_group = {k: 0.0 for k in cfg.GROUPS.keys()}
        self.total_open_lots = 0.0

    def mark_to_market(self, active_orders, current_prices):
        """Update equity based on unrealized PnL."""
        unrealized = 0.0
        for order in active_orders:
            if order.status == 'OPEN' and order.pair in current_prices:
                price = current_prices[order.pair]
                # PnL calc (simplified for FX/Gold)
                # Value = (Price - Entry) * Size * ContractSize
                if order.side == 'BUY':
                    diff = price - order.entry_price
                else:
                    diff = order.entry_price - price
                
                # Adjust for USD quote vs others
                # Simplified: Assume USD quote or conversion (Titan logic usually assumes standard lots)
                # Improve: Handle JPY/Cross rates?
                # For FTMO validation, let's assume standard USD-based PnL approx for now, 
                # or better, use proper tick value.
                # Titan Config has 'digits'.
                # Standard Lot = 100,000 units.
                # PnL = diff * lots * contract_size
                # If pair ends in USD (EURUSD), PnL is in USD.
                # If pair is USDJPY, PnL is in JPY -> Convert to USD.
                # We need conversion rates.
                # "Real Ticks for Everything" implies we have prices for crosses too.
                # But we might verify based on rough estimats for speed if conversion logic is missing.
                # Let's apply a scalar.
                
                raw_pnl = diff * order.lots * cfg.SYMBOLS[order.pair]['contract_size']
                
                # Conversion (Approximate)
                if order.pair.endswith('USD'):
                    val = raw_pnl
                elif order.pair.endswith('JPY'):
                    # Divide by USDJPY price?
                    # We need USDJPY price.
                    # Assume we have it in current_prices?
                    if 'USDJPY' in current_prices:
                        val = raw_pnl / current_prices['USDJPY']
                    else:
                        val = raw_pnl / 140.0 # Fallback
                elif order.pair.endswith('CHF'):
                    if 'USDCHF' in current_prices:
                         val = raw_pnl / current_prices['USDCHF']
                    else:
                         val = raw_pnl / 0.90
                elif order.pair.endswith('CAD'):
                    if 'USDCAD' in current_prices:
                        val = raw_pnl / current_prices['USDCAD']
                    else:
                        val = raw_pnl / 1.35
                else:
                    # Crosses (EURGBP, etc) -> hard.
                    # Assume 1.0 for simplicity in MVP, fixing later if needed.
                    val = raw_pnl
                
                unrealized += val
                
        self.equity = self.balance + unrealized
        self.peak_equity = max(self.peak_equity, self.equity)
        
        # Check Rules
        # 1. Max Total Loss
        if self.equity < (cfg.INITIAL_BALANCE - cfg.MAX_TOTAL_LOSS):
            self.max_loss_hit = True
            
        # 2. Max Daily Loss
        # Resets at midnight? passed in externally?
        # Logic: Daily Loss is max decline from Daily Start Equity?
        # FTMO: "Daily Loss Limit... equity must not fall below Daily Start Equity - Limit"
        limit = self.daily_start_equity - cfg.MAX_DAILY_LOSS
        if self.equity < limit:
            self.daily_loss_hit = True

class Order:
    def __init__(self, oid, timestamp, pair, side, lots, limit_price, tp, sl):
        self.id = oid
        self.created_at = timestamp
        self.pair = pair
        self.side = side
        self.lots = lots
        self.limit_price = limit_price
        self.tp_price = tp
        self.sl_price = sl
        self.status = 'PENDING' # PENDING, OPEN, CLOSED, CANCELLED
        self.entry_price = 0.0
        self.exit_price = 0.0
        self.close_reason = ''
        self.pnl = 0.0
        
class TickSim:
    def __init__(self):
        self.account = FTMOAccount()
        self.active_orders = [] # List of Order objects
        self.pending_orders = deque()
        self.history = []
        self.current_prices = {} # Latest price per pair
        self.last_day = None
        
    def load_signals(self):
        signals_path = os.path.join(os.path.dirname(__file__), 'signals_2025.parquet')
        df = pl.read_parquet(signals_path)
        return df.sort('timestamp')

    def load_ticks_month(self, month):
        """Load and merge ticks for all pairs for a given month."""
        print(f"Loading Ticks for Month {month}...")
        dfs = []
        months_str = f"2025{month:02d}"
        
        for pair in cfg.SYMBOLS.keys():
            # Format: TICK_ROOT/Pair/Pair_YYYYMM_ticks.parquet
            path = os.path.join(cfg.TICK_ROOT, pair, f"{pair}_{months_str}_ticks.parquet")
            if os.path.exists(path):
                # Read specific cols to save RAM: timestamp, price (bid/ask average or close?)
                # Usually tick data has bid/ask. Let's assume 'price' column or 'bid'/'ask'.
                # We need to check schema. Assuming 'timestamp', 'bid', 'ask'.
                try:
                    df = pl.read_parquet(path)
                    # Normalize: ensure 'timestamp' (datetime), 'price' (f64)
                    # If bid/ask, use bid for sell, ask for buy.
                    # Simplified: use 'price' if exists, else average.
                    cols = df.columns
                    
                    if 'price' not in cols:
                        if 'bid' in cols and 'ask' in cols:
                            df = df.with_columns(((pl.col('bid') + pl.col('ask'))/2).alias('price'))
                        else:
                            # Try 'close' if converted from OHLC? No, real ticks.
                            print(f"Skipping {pair}: Unknown columns {cols}")
                            continue
                            
                    df = df.select(['timestamp', 'price']).with_columns(pl.lit(pair).alias('pair'))
                    dfs.append(df)
                except Exception as e:
                    print(f"Error loading {path}: {e}")
        
        if not dfs:
            return None
            
        print("Merging ticks...")
        # Diagonal concat + Sort (Expensive but robust)
        full_ticks = pl.concat(dfs, how='diagonal').sort('timestamp')
        return full_ticks

    def run(self):
        signals_df = self.load_signals()
        signals_iter = signals_df.iter_rows(named=True)
        next_signal = next(signals_iter, None)
        
        # Iterate Months
        for month in range(1, 13):
            if self.account.max_loss_hit:
                print("MAX LOSS HIT. Terminating.")
                break
                
            ticks_df = self.load_ticks_month(month)
            if ticks_df is None:
                continue
                
            print(f"Simulating {len(ticks_df)} ticks...")
            
            # Iterate Ticks
            # Optimization: iter_rows is slow.
            # But we need event loop.
            # Let's try iterating chunked or converting to dicts?
            # 100M rows in python loop = SLOW.
            # We must vectorize or batch.
            
            # Batch Approach:
            # 1. Identify all signal timestamps in this month.
            # 2. Slice ticks between signals.
            # 3. For each slice, check SL/TP/Limit for active orders (Vectorized 'in range').
            # 4. Update state.
            
            # Actually, standard vector backtest logic:
            # Signals -> Orders.
            # Orders have Entry/SL/TP.
            # We need to find *when* they fill and close.
            # We can do this per-order efficiently using `search_sorted` or masks on the Pair's tick stream.
            
            # REVISED STRATEGY: Order-Centric Processing (Fastest)
            # Since we have full tick history, we don't need to step time globally IF interactions (Drawdown) are checked frequently.
            # But FTMO Daily Loss requires daily equity check.
            # Max Daily Loss is hard to check fully vectorized without reconstructing equity curve.
            # Hybrid:
            # 1. Simulate all trades independently to get EntryTime, ExitTime, PnL curve.
            # 2. Reconstruct Portfolio Equity Curve from trade paths.
            # 3. Check Violations.
            
            # Step 1: Process Signals for this month (or whole year if RAM allows loading markers).
            # We process month-by-month to checking Daily Loss? 
            # If we fail Daily Loss, we stop.
            # So we simulate trades for the month, generate High-Res Equity Curve, Check.
            
            self.process_month_vectorized(ticks_df, signals_df, month)

    def process_month_vectorized(self, ticks_df, signals_df, month):
        # Filter signals for this month
        # ... logic ...
        pass
        # (This is a complex script, I will write the skeleton and fill Vectorized logic)
        
if __name__ == "__main__":
    sim = TickSim()
    sim.run()
