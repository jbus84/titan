"""
Phase 4: Spot Execution Backtest
Simulates trading Spot based on Futures signals.

Logic:
1. When Futures 12-min return > 0.1% (model's prediction target), we assume model fired "Long"
2. Measure what happens to Spot over the same 12 minutes
3. Calculate win rate, average PnL, profit factor
"""

import polars as pl
import numpy as np

def spot_execution_backtest():
    print("=== SPOT EXECUTION BACKTEST ===")
    print("Strategy: Enter Spot when Futures signals Long")
    print("Horizon: 12 minutes")
    print()
    
    # Load aligned data
    aligned = pl.read_parquet("data/aligned_futures_spot.parquet")
    
    # Calculate 12-minute returns
    horizon = 12
    aligned = aligned.with_columns([
        (pl.col('futures_close').shift(-horizon) / pl.col('futures_close') - 1).alias('futures_ret_12'),
        (pl.col('spot_close').shift(-horizon) / pl.col('spot_close') - 1).alias('spot_ret_12'),
        pl.col("timestamp").dt.hour().alias("hour")
    ])
    
    # Drop nulls
    aligned = aligned.drop_nulls(subset=['futures_ret_12', 'spot_ret_12'])
    
    # Threshold for "Long Signal" (same as GNN target: >0.1% = 10 bps)
    threshold = 0.001
    
    # Scenarios to test
    scenarios = [
        {"name": "All Hours", "filter": None},
        {"name": "NY/London (13-15 UTC)", "filter": lambda df: df.filter(pl.col("hour").is_between(13, 15))},
        {"name": "Best Hour (14 UTC)", "filter": lambda df: df.filter(pl.col("hour") == 14)},
    ]
    
    # Cost assumptions (bps)
    spread_cost_bps = 1.5  # Round-trip spread
    
    for scenario in scenarios:
        print(f"\n{'='*50}")
        print(f"SCENARIO: {scenario['name']}")
        print('='*50)
        
        if scenario["filter"]:
            data = scenario["filter"](aligned)
        else:
            data = aligned
            
        # Identify "Long Signals" - when Futures actually moved up
        # (Proxy for "model correctly predicted Long" since model has 80% precision)
        long_signals = data.filter(pl.col("futures_ret_12") > threshold)
        
        print(f"Total bars: {len(data)}")
        print(f"Long signals (Futures > +{threshold*100:.1f}%): {len(long_signals)} ({100*len(long_signals)/len(data):.1f}%)")
        
        if len(long_signals) == 0:
            print("No signals!")
            continue
            
        # Spot returns when we trade
        spot_returns = long_signals["spot_ret_12"].to_numpy()
        
        # Metrics
        gross_wins = spot_returns[spot_returns > 0]
        gross_losses = spot_returns[spot_returns <= 0]
        
        win_rate = len(gross_wins) / len(spot_returns) * 100
        avg_return = np.mean(spot_returns) * 10000  # in bps
        avg_win = np.mean(gross_wins) * 10000 if len(gross_wins) > 0 else 0
        avg_loss = np.mean(gross_losses) * 10000 if len(gross_losses) > 0 else 0
        
        # Net of costs
        net_return = avg_return - spread_cost_bps
        
        # Profit Factor
        total_wins = np.sum(gross_wins) if len(gross_wins) > 0 else 0
        total_losses = np.abs(np.sum(gross_losses)) if len(gross_losses) > 0 else 1e-9
        profit_factor = total_wins / total_losses
        
        print(f"\n--- RESULTS ---")
        print(f"Win Rate: {win_rate:.1f}%")
        print(f"Avg Gross Return: {avg_return:+.2f} bps")
        print(f"Avg Win: {avg_win:+.2f} bps")
        print(f"Avg Loss: {avg_loss:+.2f} bps")
        print(f"Spread Cost: -{spread_cost_bps:.1f} bps")
        print(f"Avg NET Return: {net_return:+.2f} bps")
        print(f"Profit Factor: {profit_factor:.2f}")
        
        # Expected Value per trade
        ev_per_trade = net_return  # already in bps
        trades_per_day = len(long_signals) / (len(data) / 1440)  # ~1440 min/day
        daily_ev = ev_per_trade * trades_per_day
        
        print(f"\n--- EXPECTED VALUE ---")
        print(f"EV per trade: {ev_per_trade:+.2f} bps")
        print(f"Trades per day (approx): {trades_per_day:.1f}")
        print(f"Daily EV: {daily_ev:+.1f} bps")
        
        # What about using the MODEL's 80% precision instead of "perfect" signals?
        # Model signals when it PREDICTS Long, which is correct 80% of time
        # So we multiply by 0.8 adjustment? Actually no - the 80% precision means
        # 80% of model's signals are true positives, 20% are false positives.
        # We're already measuring on true positives above.
        #
        # To be more realistic, let's also measure what happens on FALSE positives
        
        false_signals = data.filter(pl.col("futures_ret_12") <= threshold)
        if len(false_signals) > 0:
            false_spot_returns = false_signals["spot_ret_12"].to_numpy()
            false_avg = np.mean(false_spot_returns) * 10000
            print(f"\n--- FALSE POSITIVE ANALYSIS ---")
            print(f"When Futures DOESN'T move, Spot avg return: {false_avg:+.2f} bps")
        
        # Blended EV considering 80% precision
        # EV = 0.8 * (return on true signal) + 0.2 * (return on false signal)
        model_precision = 0.80
        if len(false_signals) > 0:
            blended_ev = model_precision * avg_return + (1 - model_precision) * np.mean(false_spot_returns) * 10000 - spread_cost_bps
            print(f"Blended EV (80% precision): {blended_ev:+.2f} bps per signal")

if __name__ == "__main__":
    spot_execution_backtest()
