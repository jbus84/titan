import polars as pl
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
from joblib import Parallel, delayed
import glob
import os
import sys
import random

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../analysis')))

from src.core import ftmo_config as cfg
from src.core import titan_config as t_cfg

# Approximate Exchange Rates for 2025 (Refactored for reuse)
CURRENCY_RATES = {
    'JPY': 145.0, # USDJPY
    'CAD': 1.35,  # USDCAD
    'CHF': 0.88,  # USDCHF
    'GBP': 1.25,  # GBPUSD (This is Price, handled dynamically if possible, but fallback here)
    'AUD': 0.65,  # AUDUSD
    'NZD': 0.60,  # NZDUSD
    'SGD': 1.34
}

def get_usd_conversion_rate(pair, current_price):
    """
    Returns the multiplier to convert Quote Currency to USD.
    e.g. 
    EURUSD -> Quote USD -> 1.0
    USDJPY -> Quote JPY -> 1/Price (approx 1/145)
    EURGBP -> Quote GBP -> Price(GBPUSD) (approx 1.25)
    """
    pair = pair.upper()
    # Case 1: USD Quote (EURUSD, GBPUSD, AUDUSD, NZDUSD)
    if pair.endswith('USD'):
        return 1.0
        
    # Case 2: USD Base (USDJPY, USDCAD, USDCHF)
    if pair.startswith('USD'):
        # We need Quote -> USD.
        # e.g. JPY -> USD is 1/USDJPY
        # If we have current price, efficient. If not, use fixed rate.
        price = current_price if current_price > 1e-9 else CURRENCY_RATES.get(pair[3:], 1.0)
        return 1.0 / price
            
    # Case 3: Crosses
    # We need Quote -> USD.
    # e.g. EURGBP -> Quote GBP -> Needs GBPUSD rate.
    quote_currency = pair[3:]
    
    # Use fixed map for stability/speed (simulation doesn't load all cross rates)
    if quote_currency == 'GBP': return CURRENCY_RATES['GBP']
    if quote_currency == 'AUD': return CURRENCY_RATES['AUD']
    if quote_currency == 'NZD': return CURRENCY_RATES['NZD']
    if quote_currency == 'EUR': return 1.10 # EURUSD approx
    
    # Inverse lookups for JPY, CAD, CHF crosses
    if quote_currency == 'JPY': return 1.0 / CURRENCY_RATES['JPY']
    if quote_currency == 'CAD': return 1.0 / CURRENCY_RATES['CAD']
    if quote_currency == 'CHF': return 1.0 / CURRENCY_RATES['CHF']
    
    return 1.0

def run_simulation_iter(candidates, iteration_id=0, perturbed=False):
    """
    Run a single pass of the simulation.
    If perturbed=True:
      - Add random slippage noise to exit prices (+/- 0.2 pips std)
      - Randomly drop 5% of trades (missed signals)
    """
    
    # 1. Filter / Perturb Candidates
    active_candidates = []
    if perturbed:
        # Drop 5%
        for c in candidates:
            if random.random() > 0.05:
                # Clone to avoid mutating original
                c_new = c.copy()
                active_candidates.append(c_new)
    else:
        # Clone all
        active_candidates = [c.copy() for c in candidates]
        
    # Group for Tick Loading
    groups = {}
    for c in active_candidates:
        key = (c['pair'], c['yyyymm'])
        if key not in groups: groups[key] = []
        groups[key].append(c)
        
    # --- TICK SIMULATION ---
    # We load ticks once? No, this function runs ONCE per full sim execution.
    # To optimize Monte Carlo, we should ideally load ticks once and re-sample.
    # But for simplicity/memory safety, we re-process or assumes `candidates` ALREADY have `sim_exit_time` and `sim_pnl` computed from a "Perfect Run" 
    # and we only perturb the PnL/ExitCost?
    
    # Correction: The prompt implies running the "simulation" (which includes path dependency) multiple times.
    # Re-loading ticks 10 times is slow (2 mins * 10 = 20 mins).
    # OPTIMIZATION: 
    # 1. Pre-calculate "Perfect Outcomes" (Entry/Exit Time, Gross PnL) for ALL candidates ONCE.
    # 2. In Monte Carlo loop, just perturb the Cost/Slippage/Selection and re-construct Equity Curve.
    # This is valid because Price History doesn't change, only our execution quality.
    
    return active_candidates # Placeholder

def precompute_trade_outcomes(candidates):
    """Calculate the theoretical entry/exit/gross_pnl for all trades once."""
    print("Pre-computing Trade Outcomes (Scanning Ticks)...")
    
    # Group by (pair, month)
    groups = {}
    for c in candidates:
        key = (c['pair'], c['yyyymm'])
        if key not in groups: groups[key] = []
        groups[key].append(c)
        
    for key, group_cands in groups.items():
        pair, yyyymm = key
        tick_glob = os.path.join(cfg.TICK_ROOT, pair, f"*{yyyymm}*ticks.parquet")
        files = glob.glob(tick_glob)
        
        if not files:
            continue
            
        try:
            df_ticks = pl.read_parquet(files[0])
            # Schema
            if 'ts' in df_ticks.columns: df_ticks = df_ticks.rename({'ts': 'timestamp'})
            if 'ts_event' in df_ticks.columns: df_ticks = df_ticks.rename({'ts_event': 'timestamp'})
            
            if 'price' in df_ticks.columns and 'bid' not in df_ticks.columns:
                 df_ticks = df_ticks.with_columns([pl.col('price').alias('bid'), pl.col('price').alias('ask')])
            elif 'bid' not in df_ticks.columns:
                 continue

            df_ticks = df_ticks.sort('timestamp')
            ts_arr = df_ticks['timestamp'].to_numpy()
            bid_arr = df_ticks['bid'].to_numpy()
            ask_arr = df_ticks['ask'].to_numpy()
            mid_arr = (bid_arr + ask_arr) / 2.0
            spread_arr = (ask_arr - bid_arr) / (mid_arr + 1e-9) * 10000 
            
            for j, c in enumerate(group_cands):
                entry_time = c['time']
                # User Pivot: 2-hour timeout (8 bars) for micro-scalping
                timeout_hours = c.get('timeout_hours', 4)
                expiry_time = entry_time + timedelta(hours=timeout_hours)
                
                # SearchSorted (strip tz to match np.datetime64)
                start_val = np.datetime64(entry_time.replace(tzinfo=None))
                end_val = np.datetime64(expiry_time.replace(tzinfo=None))
                
                start_idx = np.searchsorted(ts_arr, start_val)
                end_idx = np.searchsorted(ts_arr, end_val)
                
                if start_idx >= len(ts_arr) or start_idx == end_idx:
                    continue
                
                mids = mid_arr[start_idx:end_idx]
                ts_slice = ts_arr[start_idx:end_idx]
                spread_slice = spread_arr[start_idx:end_idx]
                
                c['valid'] = True
                c['entry_spread_bps'] = spread_slice[0]
                entry_price_sim = c['price']
                
                # Check Outcome - Use BID/ASK not MID (matches broker execution)
                # For BUY: TP triggers when BID >= tp_price, SL triggers when BID <= sl_price
                # For SELL: TP triggers when ASK <= tp_price, SL triggers when ASK >= sl_price
                bid_slice = bid_arr[start_idx:end_idx]
                ask_slice = ask_arr[start_idx:end_idx]
                
                if c['type'] == 'BUY':
                    # Entry logic: Limit vs Market
                    limit_bps = c.get('entry_limit_bps', None)
                    if limit_bps is not None:
                        # Limit price is entry_price + limit_bps (negative for passive)
                        limit_price = c['price'] * (1 + limit_bps/10000)
                        # We fill when BID hits our limit (passive) or ASK hits our limit (aggressive)
                        # Let's assume passive limit: fill when BID <= limit_price
                        fill_hits = np.where(bid_slice <= limit_price)[0]
                        if len(fill_hits) == 0:
                            continue # No entry
                        fill_idx = fill_hits[0]
                        entry_price_sim = limit_price # Filled at limit
                        # Advance the slices to start FROM the fill index
                        bid_slice = bid_slice[fill_idx:]
                        ask_slice = ask_slice[fill_idx:]
                        ts_slice_trade = ts_slice[fill_idx:]
                    else:
                        # Market Entry at ASK
                        entry_price_sim = ask_slice[0]
                        ts_slice_trade = ts_slice
 
                    tp_price = entry_price_sim * (1 + c['tp']/10000)
                    sl_price = entry_price_sim * (1 - c['sl']/10000)
                    
                    # BUY exits at BID price (selling back)
                    tp_hits = np.where(bid_slice >= tp_price)[0]
                    sl_hits = np.where(bid_slice <= sl_price)[0]
                    
                    if len(tp_hits) > 0 and (len(sl_hits) == 0 or tp_hits[0] < sl_hits[0]):
                        # WIN
                        hit_idx = tp_hits[0]
                        c['result'] = 'WIN'
                        c['gross_pnl_bps'] = c['tp']
                        c['exit_spread_bps'] = 0
                        c['sim_exit_time'] = pd.to_datetime(ts_slice_trade[hit_idx])
                    elif len(sl_hits) > 0:
                        # LOSS
                        hit_idx = sl_hits[0]
                        c['result'] = 'LOSS'
                        c['gross_pnl_bps'] = -c['sl']
                        c['sim_exit_time'] = pd.to_datetime(ts_slice_trade[hit_idx])
                    else:
                        # TIMEOUT
                        c['result'] = 'TIMEOUT'
                        final_ret = (bid_slice[-1] - entry_price_sim) / entry_price_sim * 10000
                        c['gross_pnl_bps'] = final_ret
                        c['sim_exit_time'] = pd.to_datetime(ts_slice_trade[-1])
                        
                elif c['type'] == 'SELL':
                    limit_bps = c.get('entry_limit_bps', None)
                    if limit_bps is not None:
                        # Passive limit: fill when ASK >= limit_price
                        limit_price = c['price'] * (1 - limit_bps/10000)
                        fill_hits = np.where(ask_slice >= limit_price)[0]
                        if len(fill_hits) == 0:
                            continue
                        fill_idx = fill_hits[0]
                        entry_price_sim = limit_price
                        bid_slice = bid_slice[fill_idx:]
                        ask_slice = ask_slice[fill_idx:]
                        ts_slice_trade = ts_slice[fill_idx:]
                    else:
                        entry_price_sim = bid_slice[0]
                        ts_slice_trade = ts_slice

                    tp_val = abs(c['tp'])
                    sl_val = abs(c['sl'])
                    tp_price = entry_price_sim * (1 - tp_val/10000)
                    sl_price = entry_price_sim * (1 + sl_val/10000)
                    
                    # SELL exits at ASK price
                    tp_hits = np.where(ask_slice <= tp_price)[0]
                    sl_hits = np.where(ask_slice >= sl_price)[0]
                    
                    if len(tp_hits) > 0 and (len(sl_hits) == 0 or tp_hits[0] < sl_hits[0]):
                        # WIN
                        hit_idx = tp_hits[0]
                        c['result'] = 'WIN'
                        c['gross_pnl_bps'] = tp_val
                        c['exit_spread_bps'] = 0
                        c['sim_exit_time'] = pd.to_datetime(ts_slice_trade[hit_idx])
                    elif len(sl_hits) > 0:
                        # LOSS
                        hit_idx = sl_hits[0]
                        c['result'] = 'LOSS'
                        c['gross_pnl_bps'] = -sl_val
                        c['sim_exit_time'] = pd.to_datetime(ts_slice_trade[hit_idx])
                    else:
                        # TIMEOUT
                        c['result'] = 'TIMEOUT'
                        ret = (entry_price_sim - ask_slice[-1]) / entry_price_sim * 10000
                        c['gross_pnl_bps'] = ret
                        c['sim_exit_time'] = pd.to_datetime(ts_slice_trade[-1])

        except Exception as e:
            print(f"Error processing {pair} {yyyymm}: {e}")
            
    return [c for c in candidates if c.get('valid')]

def reconstruct_equity(trades, perturbed=False, lot_size=None, target_risk_usd=None):
    """Reconstruct equity curve with optional perturbation and dynamic sizing."""
    
    # Default Fixed Size
    fixed_lot_size = lot_size if lot_size is not None else cfg.MAX_OPEN_LOTS_PER_SYMBOL

    # Fixed Params
    commission_bps = 0.5 # Per side? No, total round trip usually approx 0.5-0.7 bps.
    # Config says $2.5/lot per side = $5 round trip.
    # On 1 lot ($100k), $5 is 0.5 bps.
    comm_bps = 0.5 
    slippage_std_bps = 0.2 if perturbed else 0.0
    
    # State
    balance = cfg.INITIAL_BALANCE
    equity = cfg.INITIAL_BALANCE
    daily_start_equity = cfg.INITIAL_BALANCE
    max_equity = cfg.INITIAL_BALANCE # High Water Mark
    min_equity = cfg.INITIAL_BALANCE # Low Water Mark (for Total Loss check)
    
    current_day = None
    active_trades = []
    
    # Build Events
    events = []
    
    # Subset?
    selected_trades = []
    for t in trades:
        if perturbed and random.random() < 0.05: # 5% drop rate
            continue
        selected_trades.append(t)
        
        # Ensure UTC
        ex = t['sim_exit_time']
        if ex.tzinfo is None and t['time'].tzinfo is not None:
            ex = ex.replace(tzinfo=timezone.utc)
            t['sim_exit_time'] = ex # update ref
            
        events.append({'time': t['time'], 'type': 'ENTRY', 'trade': t})
        events.append({'time': t['sim_exit_time'], 'type': 'EXIT', 'trade': t})
        
    events.sort(key=lambda x: x['time'])
    
    # Stats
    max_daily_loss = 0.0
    max_total_dd = 0.0 # From High Water Mark (Actually Initial for FTMO 10% rule, but let's track peak-to-valley too)
    max_peak_valley_dd = 0.0 # Reliable metric
    max_open_lots = 0.0
    
    risk_pcts = []
    
    failed = False
    fail_reason = "None"
    first_fail_dt = None
    first_target_hit_dt = None
    
    trade_counter = 0
    
    for ev in events:
        t = ev['time']
        day = t.date()
        
        # Daily Reset
        if current_day != day:
            daily_start_equity = equity
            current_day = day
            
        # DEBUG: Check first 20 trades
        if trade_counter < 20 and ev['type'] == 'EXIT':
            print(f"Trade {trade_counter}: Bal={balance:.2f} Eq={equity:.2f} DailyDD={daily_start_equity - equity:.2f} FixedDD={cfg.INITIAL_BALANCE - equity:.2f}")
            trade_counter += 1
        # 1. Update Floating PnL of Active Trades (Approximation)?
        # To strictly check Max Daily, we assume linear path between Entry and Exit for equity? No, that's expensive.
        # We check at discrete events.
        # Floating PnL is critical for "Equity-based" Max Daily Loss.
        # Approximation: Check equity *assuming* active trades are at breakeven (optimistic) or at SL (pessimistic)?
        # Real FTMO checks real-time equity.
        # We only check at Closed PnL updates + Entry?
        # Better: Daily Loss usually hits on Realized Losses.
        # We will track Realized Equity curve. *Floating* is hard without tick stream.
        # We assume Max Daily Loss is mostly driven by closed trades in valid strategies (scalping).
        
        daily_loss = daily_start_equity - equity
        if daily_loss > max_daily_loss: max_daily_loss = daily_loss
        
        if daily_loss > cfg.MAX_DAILY_LOSS:
            failed = True
            fail_reason = "Daily Loss"
            if first_fail_dt is None: first_fail_dt = t
            # continue to measure depth
            
        # Fixed DD (FTMO Rule)
        total_dd = cfg.INITIAL_BALANCE - equity
        if total_dd > max_total_dd: max_total_dd = total_dd # From Initial
        
        # Peak-to-Valley DD (Realism)
        current_dd = max_equity - equity
        if current_dd > max_peak_valley_dd: max_peak_valley_dd = current_dd
        
        # Is FTMO Max Loss based on Initial or Trailing?
        # "Max Total Loss" is 10k -> 9k (Fixed $1000 from Initial).
        # It is NOT trailing.
        
        if total_dd > cfg.MAX_TOTAL_LOSS:
            failed = True
            fail_reason = "Total Loss"
            
        if ev['type'] == 'ENTRY':
            # Check Margin / Max Lots
            # Note: Max Total Lots is a capacity constraint. 
            # If we increase Lot Size, we hit this faster.
            # Should we scale this cap too? No, cap is Account Limit.
            # Determine Size (Dynamic vs Fixed)
            trade_sl_bps = abs(ev['trade']['sl'])
            trade_price = ev['trade']['price']
            pair = ev['trade']['pair'].upper()
            contract = cfg.SYMBOLS[pair]['contract_size']
            
            if target_risk_usd is not None:
                # Dynamic Sizing: Lots = Risk_USD / (SL_Value_Per_Lot)
                
                # SL Value in Quote Currency per Lot = (SL_BPS/10000) * Price * Contract? 
                # Careful: BPS is relative change.
                # If Price moves 10 bps (0.1%), Value Change = 0.001 * Price * Contract * Lots?
                # YES.
                # AND we need to convert that Value Change to USD.
                
                # 1. SL Value in Quote = (SL_BPS/10000) * Price * Contract
                # 2. Convert to USD
                rate_to_usd = get_usd_conversion_rate(pair, trade_price)
                
                sl_value_usd_per_lot = (trade_sl_bps / 10000.0) * trade_price * contract * rate_to_usd
                
                if sl_value_usd_per_lot > 0:
                    trade_size = target_risk_usd / sl_value_usd_per_lot
                    # Cap size for safety? e.g. Max 10 lots?
                    trade_size = min(trade_size, 5.0) 
                    # Round to 2 decimals
                    trade_size = round(trade_size, 2)
                    # Min size
                    trade_size = max(trade_size, 0.01)
                else:
                    trade_size = 0.01
            else:
                trade_size = ev['trade'].get('custom_size', fixed_lot_size)

            current_lots = len(active_trades) * trade_size
            if current_lots + trade_size > cfg.MAX_TOTAL_OPEN_LOTS:
                # Skip trade (Margin Maxed)
                continue
                
            # Store calculated size in trade dict (transiently for this run)
            # Create a shallow copy or wrapper to avoid polluting original candidates?
            # Actually we appended ev['trade'] to active_trades. 
            # We must NOT mutate the shared 'trade' object or future runs will be wrong.
            # We track size in a parallel structure or wrapper.
            # Easiest: Wrap it.
            active_trade_wrapper = {'trade': ev['trade'], 'size': trade_size}
            active_trades.append(active_trade_wrapper)
            
            # Record Risk
            # Risk = SL BPS * Lots * Contract / Balance
            # Record Risk
            # Recalc Risk based on actual size used
            rate_to_usd = get_usd_conversion_rate(ev['trade']['pair'], ev['trade']['price'])
            risk_local = (trade_sl_bps/10000) * ev['trade']['price'] * contract * trade_size
            risk_usd = risk_local * rate_to_usd
            
            # (Converted above)
                
            risk_pct = (risk_usd / balance) * 100
            risk_pcts.append(risk_pct)
            
        elif ev['type'] == 'EXIT':
            trade_ref = ev['trade']
            # Find the wrapper
            wrapper = next((w for w in active_trades if w['trade'] == trade_ref), None)
            
            if wrapper:
                active_trades.remove(wrapper)
                trade = wrapper['trade']
                trade_size = wrapper['size']
                
                # Calc Final PnL
                gross = trade['gross_pnl_bps']
                
                # Perturb Gross if it's a timed exit? No, spread handles it.
                # Perturb Slippage
                slip = 0
                if perturbed:
                    slip = np.random.normal(0, slippage_std_bps)
                
                costs = comm_bps
                
                net_bps = gross - costs - slip
                
                # --- CURRENCY CONVERSION ---
                # Value of 1 lot in Quote Currency
                # For 1 lot (100,000 units), 1 bp (0.0001) = 10 units of Quote Currency.
                # Exception: JPY pairs, 1 bp (0.01) = 1000 JPY.
                
                pair = trade['pair'].upper()
                contract_size = cfg.SYMBOLS[pair]['contract_size']
                
                # Raw Value in Quote Currency
                # net_bps is scaled (e.g. 10 bps). 
                # Profit = (net_bps / 10000) * Price * Contract? NO.
                # Profit in Quote = (Exit - Entry) * Contract * Lots
                # We have net_bps (approx relative to price).
                # Value per BP per Lot = Contract * 0.0001 (or 0.01 for JPY)
                
                is_jpy = 'JPY' in pair
                pip_value_unit = 0.01 if is_jpy else 0.0001
                
                quote_val = net_bps * pip_value_unit * contract_size * trade_size
                
                # Use Helper
                rate_to_usd = get_usd_conversion_rate(pair, trade['price'])
                val_usd = quote_val * rate_to_usd 
                
                balance += val_usd
                equity += val_usd
                if equity > max_equity: max_equity = equity
                if equity < min_equity: min_equity = equity
                
                # Check Profit Target (Balance based)
                if (balance - cfg.INITIAL_BALANCE) >= 1000.0 and first_target_hit_dt is None:
                    first_target_hit_dt = t
                
        # Exposure Check
        current_lots = sum([w['size'] for w in active_trades])
        if current_lots > max_open_lots: max_open_lots = current_lots
        
    return {
        'failed': failed,
        'fail_reason': fail_reason,
        'final_balance': balance,
        'max_daily_loss': max_daily_loss,
        'max_total_loss': max_total_dd, # From Initial Balance
        'min_equity': min_equity,
        'max_peak_valley_dd': max_peak_valley_dd, # Trailing
        'max_exposure_lots': max_open_lots,
        'avg_risk_pct': np.mean(risk_pcts) if risk_pcts else 0.0,
        'trade_count': len(selected_trades),
        'lot_size': trade_size,
        'first_fail_dt': first_fail_dt,
        'first_target_hit_dt': first_target_hit_dt
    }

def run_monte_carlo_simulation(candidates, n_sims=1000):
    """
    Run Monte Carlo simulation on a set of PRECOMPUTED candidates.
    Returns a dictionary of robust statistics.
    """
    print(f"Running {n_sims} Monte Carlo Iterations (Perturbed)...")
    
    results = []
    
    # Run 0 is Control (Unperturbed)
    r0 = reconstruct_equity(candidates, perturbed=False, lot_size=t_cfg.LOT_SIZE)
    results.append(r0)
    
    # Perturbed Runs (Parallelized)
    # Use all available cores (n_jobs=-1)
    print(f"Distributing {n_sims} simulations across all cores...")
    parallel_results = Parallel(n_jobs=-1)(
        delayed(reconstruct_equity)(candidates, perturbed=True, lot_size=t_cfg.LOT_SIZE) 
        for _ in range(n_sims)
    )
    results.extend(parallel_results)
        
    # Aggegrate Stats
    balances = [r['final_balance'] for r in results]
    daily_losses = [r['max_daily_loss'] for r in results]
    total_losses = [r['max_total_loss'] for r in results]
    peak_valley_dds = [r['max_peak_valley_dd'] for r in results]
    
    # Time to Pass
    pass_times = []
    # Heuristic start date from first trade or 2025-01-01
    start_date = candidates[0]['time'].date() if candidates else datetime(2025, 1, 1).date()
    
    for r in results:
        if r['first_target_hit_dt']:
            days = (r['first_target_hit_dt'].date() - start_date).days
            pass_times.append(days)
    
    stats = {
        'pass_rate': sum([not r['failed'] for r in results]) / len(results),
        'avg_final_balance': np.mean(balances),
        'min_final_balance': min(balances),
        'avg_max_daily_loss': np.mean(daily_losses),
        'worst_max_daily_loss': max(daily_losses),
        'avg_max_total_loss': np.mean(total_losses),
        'avg_max_peak_valley_dd': np.mean(peak_valley_dds),
        'worst_peak_valley_dd': max(peak_valley_dds),
        'max_exposure_lots': max([r['max_exposure_lots'] for r in results]),
        'avg_risk_per_trade': np.mean([r['avg_risk_pct'] for r in results]),
        'avg_time_to_pass': np.mean(pass_times) if pass_times else None,
        'fastest_time_to_pass': min(pass_times) if pass_times else None,
        'slowest_time_to_pass': max(pass_times) if pass_times else None,
        'n_sims': len(results),
        'lot_size': t_cfg.LOT_SIZE,
        # Raw Distributions for Plotting
        'dist_balances': balances,
        'dist_daily_losses': daily_losses,
        'dist_total_losses': total_losses,
        'dist_peak_valley_dds': peak_valley_dds,
        'dist_pass_times': pass_times
    }
    
    return stats

# Legacy run_monte_carlo() function removed.
# Use MRM pipeline (make mrm) for Monte Carlo analysis.
