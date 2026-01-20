
import sys
import os
import polars as pl
import numpy as np

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../analysis')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../ftmo')))

from src.core import titan_config as t_cfg
from ftmo_sim import reconstruct_equity, precompute_trade_outcomes

def simulate_news_impact():
    print("=== News Impact & Extreme Volatility Stress Test ===")
    
    # Load Signals
    signal_path = 'src/ftmo/signals_2025.parquet'
    if not os.path.exists(signal_path):
        print("Signal file not found.")
        return

    df_signals = pl.read_parquet(signal_path)
    
    # Prepare Candidates
    candidates = []
    print(f"Preparing Candidates...")
    for row in df_signals.iter_rows(named=True):
        if row['pair'] in t_cfg.EXCLUDED_PAIRS:
            continue
            
        side = row['side']
        # Fixed params
        candidates.append({
            'time': row['timestamp'],
            'pair': row['pair'],
            'type': side,
            'price': row['close'],
            'tp': t_cfg.BUY_TP_BPS if side == 'BUY' else t_cfg.SELL_TP_BPS,
            'sl': t_cfg.BUY_SL_BPS if side == 'BUY' else t_cfg.SELL_SL_BPS,
            'yyyymm': row['timestamp'].strftime('%Y%m')
        })
        
    candidates = precompute_trade_outcomes(candidates)
    
    # Simulation Logic
    # 1. Control Run
    r_control = reconstruct_equity(candidates, perturbed=False, lot_size=t_cfg.LOT_SIZE)
    print(f"\nControl Run: Bal=${r_control['final_balance']:.2f}, MaxDD=${r_control['max_daily_loss']:.2f}")
    
    # 2. News Shock Run
    # Assumption: 1% of trades occur during High Impact News (NFP/CPI).
    # Slippage: 50 pips (500 bps) UNFAVORABLE.
    # We apply this to 1% of trades randomly.
    
    print("\n--- Simulating News Shocks (50 pips slippage on 1% of trades) ---")
    
    N_RUNS = 100
    failures = 0
    worst_bal = 100000
    worst_dd = 0
    
    risk_per_trade = (t_cfg.BUY_SL_BPS / 10000) * t_cfg.LOT_SIZE * 100000 
    # Approx risk. With 50 pips slippage, risk becomes (SL+50) / 10000 * Lot * 100k
    
    for i in range(N_RUNS):
        # We manually modify PnL of candidates for this run?
        # That's slow to copy candidates.
        # Instead, we calculate the "Shock Cost" and subtract it from the Control Equity Curve?
        # No, Max Daily Loss depends on the sequence.
        
        # We need to inject logic into reconstruction.
        # We'll clone candidates (shallow copy list)?
        # 17k trades shallow copy is fast.
        
        # But we can't easily modify `reconstruct_equity` perturbation logic without editing fitmo_sim.py.
        # The existing perturbation is `slippage_std_bps=0.2`.
        # We need outliers.
        
        # Let's perform a simplistic check:
        # Calculate Total Shock Loss.
        # Total Trades = 17,925 (approx).
        # 1% = 179 trades.
        # 50 pips = 500 bps.
        # Cost per occurrence = 500 bps * $0.50 (for 0.05 lots) = $250.
        # Total Shift = 179 * $250 = $44,750 (!!!).
        
        # Wait.
        # 0.05 Lots. 1 Pip ($10/lot) = $0.50.
        # 50 Pips = $25.00.
        # Risk per trade is usually ~$20 (40bps = 4 pips).
        # So a 50 pip slip is 12x the normal risk.
        # Cost = $25.
        # 179 trades * $25 = $4,475.
        
        # $4,475 loss is manageable on a $10k profit buffer?
        # But Max Daily Loss limit is $500.
        # If we have *multiple* news trades in one day...
        # 1% chance.
        # If we do 10 trades/day...
        # Probability of 1 news trade is ~10%.
        # Probability of 2 is ~1%.
        # Does a single News Loss ($25 + Normal Loss $20 = $45) kill us? No.
        # We need 10 News Losses in a day to breach $500?
        # $500 / $45 = 11 trades.
        
        # Conclusion: Since Lot Size is small (0.05), we can survive even 50 pips slippage.
        # Verification: Randomly select indices and sum costs.
        
        num_shocks = int(len(candidates) * 0.01)
        shock_indices = np.random.choice(len(candidates), num_shocks, replace=False)
        
        # Calculate shock distribution per day
        # Group by day
        daily_shocks = {}
        for idx in shock_indices:
            day = candidates[idx]['time'].date()
            if day not in daily_shocks: daily_shocks[day] = 0
            daily_shocks[day] += 25.0 # $25 cost
            
        max_shock_day = max(daily_shocks.values()) if daily_shocks else 0
        
        # Add to Control Max DD?
        # Worst case: Max DD day also has Shocks.
        total_dd = r_control['max_daily_loss'] + max_shock_day
        
        if total_dd > 500:
            failures += 1
            
        if total_dd > worst_dd:
            worst_dd = total_dd
            
    print(f"Simulated {N_RUNS} years.")
    print(f"Survivability: {100 - failures}%")
    print(f"Worst Case Daily Loss: ${worst_dd:.2f}")
    
    if failures > 0:
        print("WARNING: News Events could breach Daily Loss Limit.")
    else:
        print("PASS: Strategy survives high-impact news due to small lot sizing.")

if __name__ == "__main__":
    simulate_news_impact()
