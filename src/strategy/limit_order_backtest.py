"""
Limit Order Scalping Backtest Engine
====================================
A robust Polars-based backtester for mechanical limit order strategies.

Key Features:
- Limit Order Simulation: Checks if Low < Limit Price (Buy) or High > Limit Price (Sell).
- Configurable Parameters: Limit distance, holding period, session filters.
- Performance Metrics: Net PnL, Win Rate, Drawdown, Sharpe Ratio.

Usage:
    tester = LimitOrderBacktest(pair='XAUUSD', cost_bps=1.0)
    tester.load_data('path/to/ticks.parquet')
    results = tester.run(limit_bps=40, direction='buy', hold_bars=1)
"""

import polars as pl
import numpy as np
import pandas as pd
from datetime import timedelta
import glob
import os

class LimitOrderBacktest:
    def __init__(self, pair: str, cost_bps: float, bar_size: str = '15m'):
        self.pair = pair
        self.cost_bps = cost_bps
        self.bar_size = bar_size
        self.data = None

    def load_data(self, path_pattern: str, cache=True):
        """Load tick data and resample to bars (with caching)."""
        cache_path = f"data/cache_{self.pair}_{self.bar_size}.parquet"
        
        if cache and os.path.exists(cache_path):
            print(f"Loading cached {self.pair} data from {cache_path}...")
            self.data = pl.read_parquet(cache_path).sort('timestamp')
            print(f"Loaded {len(self.data):,} bars from cache.")
            return

        print(f"Loading {self.pair} data from {path_pattern}...")
        files = sorted(glob.glob(path_pattern))
        if not files:
            raise FileNotFoundError(f"No files found for pattern: {path_pattern}")

        q = pl.scan_parquet(files)
        
        # Schema standardization
        schema_cols = q.collect_schema().names()
        if 'ts' in schema_cols:
            q = q.rename({'ts': 'timestamp'})
            
        if 'mid' not in schema_cols:
            if 'bid' in schema_cols and 'ask' in schema_cols:
                q = q.with_columns(((pl.col('bid') + pl.col('ask')) / 2).alias('mid'))
            elif 'close' in schema_cols:
                q = q.with_columns(pl.col('close').alias('mid'))

        # Resample to bars
        print("Resampling ticks to bars...")
        self.data = (
            q.sort('timestamp')
             .group_by_dynamic('timestamp', every=self.bar_size)
             .agg([
                 pl.col('mid').first().alias('open'),
                 pl.col('mid').max().alias('high'),
                 pl.col('mid').min().alias('low'),
                 pl.col('mid').last().alias('close')
             ])
             .collect()  # Eager load
             .sort('timestamp')
        )
        
        if cache:
            print(f"Saving cache to {cache_path}...")
            self.data.write_parquet(cache_path)
            
        print(f"Loaded {len(self.data):,} {self.bar_size} bars.")

    def run(self, limit_dist_bps: float, direction: str, hold_bars: int = 1, session: str = None):
        """
        Run the backtest.
        
        Logic:
        1. At start of bar, place Limit Order at Open * (1 +/- limit_dist).
        2. Check if High/Low hits the limit during the bar.
        3. If filled, exit after 'hold_bars'.
           - Simplification: Exit at Close of (current + hold_bars)
        """
        df = self.data.clone()
        
        # Calculate returns for analysis
        df = df.with_columns([
            (pl.col('close').pct_change() * 10000).alias('ret'),
            (pl.col('timestamp').dt.hour()).alias('hour')
        ])
        
    def run(self, limit_dist_bps: float, direction: str, hold_bars: int = 1, session: str = None, mode: str = 'limit_intraday', return_log: bool = False):
        """
        Run the backtest.
        mode: 
          - 'limit_intraday': Place limit at Open +/- dist. Fill if Low/High touches.
          - 'fade_on_close': If Bar Return (Close/PrevClose) exceeds dist, Enter Market at Close.
        """
        df = self.data.clone()
        
        # Calculate returns for analysis
        df = df.with_columns([
            (pl.col('close').pct_change() * 10000).alias('ret'),
            (pl.col('timestamp').dt.hour()).alias('hour'),
            (pl.col('timestamp').dt.strftime('%Y-%m')).alias('month'),
            pl.col('close').shift(1).alias('prev_close')
        ])
        
        # Session Filter
        if session:
            if session == 'London':
                df = df.filter(pl.col('hour').is_between(7, 15))
            elif session == 'NY':
                df = df.filter(pl.col('hour').is_between(12, 20))
            elif session == 'Asian':
                df = df.filter(pl.col('hour').is_in([21,22,23,0,1,2,3,4,5,6]))
            elif session == 'Liquid':
                df = df.filter(pl.col('hour').is_between(7, 19))
            elif session.startswith('Hour_'):
                try:
                    h = int(session.split('_')[1])
                    df = df.filter(pl.col('hour') == h)
                except:
                    pass

        # === MODE 1: LIMIT INTRADAY ===
        if mode == 'limit_intraday':
            if direction.lower() == 'buy':
                df = df.with_columns([(pl.col('open') * (1 - limit_dist_bps/10000)).alias('entry_price')])
                df = df.with_columns((pl.col('low') <= pl.col('entry_price')).alias('filled'))
                df = df.with_columns(pl.col('close').shift(-hold_bars).alias('exit_price'))
                # PnL: Buy at Limit, Exit at Future Close
                # pnl = (exit - entry)/entry
                
            elif direction.lower() == 'sell':
                df = df.with_columns([(pl.col('open') * (1 + limit_dist_bps/10000)).alias('entry_price')])
                df = df.with_columns((pl.col('high') >= pl.col('entry_price')).alias('filled'))
                df = df.with_columns(pl.col('close').shift(-hold_bars).alias('exit_price'))
        
        # === MODE 2: FADE ON CLOSE (Mean Reversion) ===
        elif mode == 'fade_on_close':
            if direction.lower() == 'buy':
                # Return < -limit => Buy (Fade Drop)
                df = df.with_columns((pl.col('ret') < -limit_dist_bps).alias('filled'))
                df = df.with_columns(pl.col('close').alias('entry_price'))
                df = df.with_columns(pl.col('close').shift(-hold_bars).alias('exit_price'))
                
            elif direction.lower() == 'sell':
                # Return > limit => Sell (Fade Rally)
                df = df.with_columns((pl.col('ret') > limit_dist_bps).alias('filled'))
                df = df.with_columns(pl.col('close').alias('entry_price'))
                df = df.with_columns(pl.col('close').shift(-hold_bars).alias('exit_price'))

        # === MODE 3: MOMENTUM TREND (Breakout/Continuation) ===
        elif mode == 'momentum_trend':
            if direction.lower() == 'buy':
                # Return > limit => Buy (Follow Rally)
                df = df.with_columns((pl.col('ret') > limit_dist_bps).alias('filled'))
                df = df.with_columns(pl.col('close').alias('entry_price'))
                df = df.with_columns(pl.col('close').shift(-hold_bars).alias('exit_price'))
                
            elif direction.lower() == 'sell':
                # Return < -limit => Sell (Follow Drop)
                df = df.with_columns((pl.col('ret') < -limit_dist_bps).alias('filled'))
                df = df.with_columns(pl.col('close').alias('entry_price'))
                df = df.with_columns(pl.col('close').shift(-hold_bars).alias('exit_price'))
        
        # Common PnL Logic
        filled_trades = df.filter(pl.col('filled') & pl.col('exit_price').is_not_null())
        
        # Debug
        if len(filled_trades) == 0:
             # Only print occasionally to avoid spam
             if limit_dist_bps == 40 and direction.lower() == 'buy':
                 print(f"DEBUG: 0 trades for {direction} {limit_dist_bps} {mode} (after null/exit filter)")
        
        if len(filled_trades) == 0:
            return {'trades': 0, 'net_pnl': 0.0}

        if direction.lower() == 'buy':
             pnl = ((filled_trades['exit_price'] - filled_trades['entry_price']) / filled_trades['entry_price'] * 10000)
        else:
             pnl = ((filled_trades['entry_price'] - filled_trades['exit_price']) / filled_trades['entry_price'] * 10000)

        # Performance Metrics
        gross_pnl = pnl.mean()
        net_pnl = gross_pnl - self.cost_bps
        win_rate = (pnl > 0).mean() * 100
        
        # Total Return (in bps, uncompounded sum)
        total_pnl = (pnl - self.cost_bps).sum()
        
        if return_log:
             return filled_trades.select([
                 pl.col('timestamp'),
                 pl.col('month'),
                 pl.col('hour'),
                 pl.col('entry_price'),
                 pl.col('exit_price'),
                 pnl.alias('gross_pnl'),
                 (pnl - self.cost_bps).alias('net_pnl')
             ])

        return {
            'trades': len(filled_trades),
            'gross_avg': gross_pnl,
            'net_avg': net_pnl,
            'total_net': total_pnl,
            'win_rate': win_rate,
            'pnl_series': pnl - self.cost_bps
        }

    def sweep(self, limits, hold_periods=[1], sessions=['All', 'London', 'NY', 'Asian', 'Hour_16', 'Hour_22', 'Hour_23'], mode='limit_intraday'):
        """Run a parameter sweep."""
        results = []
        print(f"\\nStarting Sweep for {self.pair} (Cost={self.cost_bps} bps, Mode={mode})...")
        print(f"{'Session':<10} | {'Dir':<4} | {'Limit':<5} | {'Hold':<4} | {'Trades':<6} | {'Net Avg':<7} | {'Total Net':<9} | {'Win%':<5} | {'Sharpe':<6}")
        print("-" * 90)
        
        for sess in sessions:
            for d in ['buy', 'sell']:
                for dist in limits:
                    for h in hold_periods:
                        try:
                            # Pass mode to run()
                            res = self.run(dist, d, hold_bars=h, session=sess, mode=mode)
                            
                            # Show results even if few trades (for debugging)
                            if True: 
                                # Fix for Polars Series std
                                std_dev = res['pnl_series'].std()
                                sharpe = res['net_avg'] / std_dev if (std_dev and std_dev > 0) else 0
                                
                                print(f"{sess:<10} | {d.upper():<4} | {dist:<5} | {h:<4} | {res['trades']:<6} | {res['net_avg']:>7.3f} | {res['total_net']:>9.1f} | {res['win_rate']:>5.1f} | {sharpe:>6.2f}")
                                results.append({
                                    'session': sess, 'dir': d, 'limit': dist, 'hold': h,
                                    'trades': res['trades'], 'net_avg': res['net_avg'],
                                    'total_net': res['total_net'], 'win': res['win_rate'], 'sharpe': sharpe
                                })
                        except Exception as e:
                            print(f"Error: {e}")
                            pass
        return pd.DataFrame(results)

    def run_monthly_breakdown(self, limit_dist_bps: float, direction: str, hold_bars: int = 1, session: str = None, mode: str = 'limit_intraday'):
        """Run backtest and print monthly stats."""
        print(f"\\n--- Monthly Breakdown: {self.pair} {direction.upper()} {limit_dist_bps}bps ({session or 'All'}) ---")
        
        # Clone and Prep
        df = self.data.clone()
        df = df.with_columns([
            (pl.col('close').pct_change() * 10000).alias('ret'),
            (pl.col('timestamp').dt.hour()).alias('hour'),
            (pl.col('timestamp').dt.strftime('%Y-%m')).alias('month'),
            pl.col('close').shift(1).alias('prev_close')
        ])

        # Session Filter
        if session:
            if session == 'London':
                df = df.filter(pl.col('hour').is_between(7, 15))
            elif session == 'NY':
                df = df.filter(pl.col('hour').is_between(12, 20))
            elif session == 'Asian':
                df = df.filter(pl.col('hour').is_in([21,22,23,0,1,2,3,4,5,6]))
            elif session == 'Liquid':
                df = df.filter(pl.col('hour').is_between(7, 19))
            elif session.startswith('Hour_'):
                try:
                    h = int(session.split('_')[1])
                    df = df.filter(pl.col('hour') == h)
                except:
                    pass

        # Strategy Logic (Mode 2: Fade on Close)
        if mode == 'fade_on_close':
            if direction.lower() == 'buy':
                df = df.with_columns((pl.col('ret') < -limit_dist_bps).alias('filled'))
                df = df.with_columns(pl.col('close').alias('entry_price'))
                df = df.with_columns(pl.col('close').shift(-hold_bars).alias('exit_price'))
            elif direction.lower() == 'sell':
                df = df.with_columns((pl.col('ret') > limit_dist_bps).alias('filled'))
                df = df.with_columns(pl.col('close').alias('entry_price'))
                df = df.with_columns(pl.col('close').shift(-hold_bars).alias('exit_price'))

        filled_trades = df.filter(pl.col('filled') & pl.col('exit_price').is_not_null())
        
        if len(filled_trades) == 0:
            print("No trades found.")
            return

        # PnL
        if direction.lower() == 'buy':
             pnl_expr = ((pl.col('exit_price') - pl.col('entry_price')) / pl.col('entry_price') * 10000) - self.cost_bps
        else:
             pnl_expr = ((pl.col('entry_price') - pl.col('exit_price')) / pl.col('entry_price') * 10000) - self.cost_bps
             
        filled_trades = filled_trades.with_columns(pnl_expr.alias('net_pnl'))
        
        # Aggregate by Month
        monthly = filled_trades.group_by('month').agg([
            pl.count('net_pnl').alias('trades'),
            pl.sum('net_pnl').alias('total_net'),
            pl.mean('net_pnl').alias('avg_net'),
            (pl.col('net_pnl') > 0).mean().alias('win_rate')
        ]).sort('month')
        
        print(f"{'Month':<10} | {'Trades':<6} | {'Total Net':<10} | {'Avg Net':<8} | {'Win%':<6}")
        print("-" * 55)
        for row in monthly.iter_rows(named=True):
            print(f"{row['month']:<10} | {row['trades']:<6} | {row['total_net']:>10.1f} | {row['avg_net']:>8.2f} | {row['win_rate']*100:>5.1f}%")


if __name__ == "__main__":
    print("Scanning GBPUSD, EURUSD, USDJPY for Trend/Momentum Edges (Retail Logic)...")
    
    pairs = ['GBPUSD', 'EURUSD', 'USDJPY']
    
    print("\nStarting Momentum Sweep (Mode=momentum_trend)...")
    print("Logic: If Ret > Limit, BUY (Follow). If Ret < -Limit, SELL (Follow).")
    
    # We test larger moves (breakouts) and longer holds (trends)
    limits = range(10, 45, 5)
    holds = [4, 16] # 1 Hour, 4 Hours
    
    print(f"{'Pair':<8} | {'Session':<10} | {'Dir':<4} | {'Limit':<5} | {'Hold':<4} | {'Trades':<6} | {'Net Avg':<7} | {'Total Net':<9} | {'Win%':<5} | {'Sharpe':<6}")
    print("-" * 100)
    
    for pair in pairs:
        print(f"--- {pair} ---")
        try:
            tester = LimitOrderBacktest(pair, cost_bps=0.5)
            # Adjust path based on pair
            if pair == 'GBPUSD':
                tester.load_data('data/tick/GBPUSD/GBPUSD_*_ticks.parquet')
            elif pair == 'EURUSD':
                tester.load_data('data/tick/EURUSD/EURUSD_*_ticks.parquet')
            elif pair == 'USDJPY':
                tester.load_data('data/tick/USDJPY/USDJPY_*_ticks.parquet')
                
            for sess_name, sess_hours in [('Liquid', 'Liquid')]:
                for direction in ['buy', 'sell']:
                    for limit in limits:
                        for hold in holds:
                            try:
                                res = tester.run(limit, direction, hold_bars=hold, session=sess_hours, mode='momentum_trend')
                                
                                # Filter for decent volume
                                if res['trades'] > 50:
                                    # Sharpe Proxy
                                    std = res['pnl_series'].std()
                                    sharpe = res['net_avg'] / std if std > 0 else 0
                                    
                                    print(f"{pair:<8} | {sess_name:<10} | {direction.upper():<4} | {limit:<5} | {hold:<4} | {res['trades']:<6} | {res['net_avg']:>7.3f} | {res['total_net']:>9.1f} | {res['win_rate']:>5.1f} | {sharpe:>6.2f}")
                            except Exception as e:
                                pass
        except Exception as e:
            print(f"Error loading {pair}: {e}")
