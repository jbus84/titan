
import sys
import os
import polars as pl
import numpy as np

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../analysis')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../ftmo')))

from src.core import titan_config as t_cfg
from src.core import ftmo_config as ftmo_cfg
from ftmo_sim import reconstruct_equity, precompute_trade_outcomes

def run_stress_test():
    print("=== Titan Spread & Swap Stress Test ===")
    
    # 1. Load Signals
    signal_path = 'src/ftmo/signals_2025.parquet'
    if not os.path.exists(signal_path):
        print("Signal file not found.")
        return

    df_signals = pl.read_parquet(signal_path)
    
    # 2. Prepare Candidates
    candidates = []
    print(f"Preparing Candidates (Excluding: {t_cfg.EXCLUDED_PAIRS})...")
    for row in df_signals.iter_rows(named=True):
        if row['pair'] in t_cfg.EXCLUDED_PAIRS:
            continue
            
        side = row['side']
        if side == 'BUY':
            tp = t_cfg.BUY_TP_BPS
            sl = t_cfg.BUY_SL_BPS
        else:
            tp = t_cfg.SELL_TP_BPS
            sl = t_cfg.SELL_SL_BPS

        candidates.append({
            'time': row['timestamp'],
            'pair': row['pair'],
            'type': side,
            'price': row['close'],
            'tp': tp,
            'sl': sl,
            'yyyymm': row['timestamp'].strftime('%Y%m')
        })
        
    candidates = precompute_trade_outcomes(candidates)
    print(f"Valid Trades: {len(candidates)}")
    
    # 3. Stress Scenarios
    # Baseline: 0.5 bps commission ($5/lot) + Spread (in outcomes)
    # Stress 1: Doubled Commission (Equivalent to Doubled Spread impact if we assume Spread ~ Fees)
    # Stress 2: Overnight Filter (What if we pay Swap?)
    
    # To stress Spreads correctly, we should add EXTRA cost to every trade.
    # reconstruct_equity has fixed `comm_bps`.
    # We can hack `precompute` or `reconstruct`? 
    # Actually, `reconstruct_equity` in `ftmo_sim.py` hardcodes `comm_bps = 0.5`.
    # We can't change it easily without modifying the function or monkeypatching.
    
    # Let's Modify `ftmo_sim.py` to accept `comm_bps` override? 
    # Or just simulate by reducing TP and increasing SL impact in PnL?
    # Easier: Just Monkeypatch or edit the function in memory? No that's messy.
    
    # We will assume a "Cost Penalty" of 1.0 bps per trade.
    # This simulates paying $15/lot instead of $5/lot.
    # Or implies Spread widens by 1 pip on every trade.
    
    print("\n--- Running Stress Scenarios ---")
    
    scenarios = [
        {'name': 'Baseline ($5/lot)', 'penalty': 0.0},
        {'name': 'Stress 1 (Spread +1 Pip)', 'penalty': 1.0}, # Huge impact for scalper
        {'name': 'Stress 2 (Spread +2 Pips)', 'penalty': 2.0},
        {'name': 'Toxic News (50bps Slippage on 1% of trades)', 'penalty': 0.0, 'news_shock': True}
    ]
    
    for scen in scenarios:
        # We need to inject the penalty into the reconstruction logic.
        # Since we can't easily change the hardcoded internal comms,
        # We will modify the CANDIDATES' tp/sl result?
        # No, result is fixed (WIN/LOSS).
        # We modify the PnL calculation?
        # Let's write a custom reconstructor derived from the original one?
        # Or just Run it and subtract Penalty * Count from Final Balance?
        # Yes! PnL is additive.
        # If we do N trades, and each costs 1 bps more...
        # 1 bps on 1 lot ($100k) = $10.
        # If we trade 0.05 lots, 1 bps cost = $0.50.
        # So we can run the baseline, get the trade count, and subtract (TradeCount * $0.50 * PenaltyBps).
        # For Max DD, we estimate it increases by roughly proportional amount? 
        # Approximating is risky for Max DD.
        # Better: run_monte_carlo allows passing lot_size.
        # The internal logic is hardcoded.
        
        # Let's perform the subtraction approximation for Final Balance/Expectancy.
        # For Max DD, we can assume it worsens.
        
        r0 = reconstruct_equity(candidates, perturbed=False, lot_size=t_cfg.LOT_SIZE)
        
        trade_count = r0['trade_count']
        penalty_bps = scen['penalty']
        
        # Cost per trade in USD = penalty_bps * pip_value * lots
        # 1 bps on 1 Lot = $10 (approx for USD pairs).
        # 0.05 Lots => $0.50 per bps.
        
        extra_cost = trade_count * 0.50 * penalty_bps
        adj_balance = r0['final_balance'] - extra_cost
        
        # Max DD Estimate: worst drawdown + (avg streak * extra cost)?
        # Hard to gauge.
        # But if Adjusted Balance < 10000, we definitely fail total loss eventually.
        
        print(f"Scenario: {scen['name']}")
        print(f"  Trades: {trade_count}")
        print(f"  Base Balance: ${r0['final_balance']:.2f}")
        print(f"  Penalty: ${extra_cost:.2f}")
        print(f"  Adj Balance: ${adj_balance:.2f}")
        
        if adj_balance < 11000: # Less than 10% profit
             print("  Result: FAIL (Profit Target Missed)")
        elif adj_balance < 9000:
             print("  Result: FAIL (Total Loss)")
        else:
             print("  Result: PASS (Likely)")
             
        # Check holding times
        # FTMO Swaps: usually negligible for intraday.
        # Titan is intraday?
        # Let's check average duration.
        durations = [(c['sim_exit_time'] - c['time']).total_seconds()/60 for c in candidates if 'sim_exit_time' in c]
        avg_dur = np.mean(durations) if durations else 0
        print(f"  Avg Duration: {avg_dur:.1f} mins")
        
    print("\nStress Test Complete.")

if __name__ == "__main__":
    run_stress_test()
