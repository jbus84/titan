
import polars as pl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from datetime import datetime, timezone

# Add project root
sys.path.append(os.getcwd())
try:
    from src.strategy.ftmo_sim import precompute_trade_outcomes
except ImportError:
    print("Run from root")
    sys.exit(1)

from src.forge.train import TitanTrainer

def simulate_irs():
    print("=== Index-Relative Strength Prototype (Phase 88.3) ===")
    
    trainer = TitanTrainer()
    df = trainer.load_data()
    
    timeframes = ['15m', '1h', '4h']
    
    for tf in timeframes:
        print(f"\n--- Simulating {tf} IRS ---")
        
        # Resample
        df_res = df.select(["timestamp", "pair", "close"])
        df_res = df_res.group_by_dynamic("timestamp", every=tf, group_by="pair").agg(pl.col("close").last())
        pdf = df_res.pivot(index="timestamp", on="pair", values="close").to_pandas()
        pdf = pdf.set_index("timestamp").sort_index().ffill().dropna()
        
        # Recalculate Indices
        units = pd.DataFrame(index=pdf.index)
        units['USD'] = 1.0
        if 'EURUSD' in pdf.columns: units['EUR'] = pdf['EURUSD']
        if 'GBPUSD' in pdf.columns: units['GBP'] = pdf['GBPUSD']
        if 'USDJPY' in pdf.columns: units['JPY'] = 1.0 / pdf['USDJPY']
        if 'AUDUSD' in pdf.columns: units['AUD'] = pdf['AUDUSD']
        if 'USDCAD' in pdf.columns: units['CAD'] = 1.0 / pdf['USDCAD']
        if 'USDCHF' in pdf.columns: units['CHF'] = 1.0 / pdf['USDCHF']
        if 'NZDUSD' in pdf.columns: units['NZD'] = pdf['NZDUSD']
        curs = units.columns.tolist()
        
        indices = pd.DataFrame(index=units.index)
        for c1 in curs:
            cross_rates = []
            for c2 in curs:
                if c1 == c2: continue
                cross_rates.append(units[c1] / units[c2])
            indices[f"{c1}_INDEX"] = np.exp(np.mean([np.log(r) for r in cross_rates], axis=0))
        
        # Trading Loop
        trade_targets = [('EURGBP', 'EUR', 'GBP'), ('GBPUSD', 'GBP', 'USD'), ('AUDUSD', 'AUD', 'USD')]
        all_candidates = []
        
        for pair, c_base, c_quote in trade_targets:
            market_price = pdf[pair]
            theory_price = indices[f"{(c_base)}_INDEX"] / indices[f"{(c_quote)}_INDEX"]
            gap = np.log(market_price) - np.log(theory_price)
            
            # Constant Window (120 bars) hypothesis
            window = 120
            # If TF=4h, Window=120 (20 Days). Z-Score of Structure.
            # If TF=15m, Window=120 (30 Hours). Z-Score of Micro-Structure.
            
            rolling_mean = gap.rolling(window).mean()
            rolling_std = gap.rolling(window).std()
            z_score = (gap - rolling_mean) / rolling_std
            
            position = 0
            entry_idx = 0
            entry_th = 2.0
            
            for i in range(len(z_score)):
                z = z_score.iloc[i]
                if pd.isna(z) or i < window: continue
                
                # Check OOS Date (2022+)
                ts = z_score.index[i]
                if ts.year < 2022: continue
                
                if position == 0:
                    if z > entry_th:
                        position = -1
                        entry_idx = i
                    elif z < -entry_th:
                        position = 1
                        entry_idx = i
                elif position == 1:
                    if z >= 0:
                        entry_ts = z_score.index[entry_idx]
                        duration_hrs = (ts - entry_ts).total_seconds() / 3600.0
                        all_candidates.append({
                            'pair': pair, 'time': entry_ts, 'price': market_price.iloc[entry_idx], 'type': 'BUY', 
                            'tp': 1000, 'sl': 1000, 'timeout_hours': max(1.0, duration_hrs), 'strat': 'IRS',
                            'yyyymm': entry_ts.strftime('%Y%m')
                        })
                        position = 0
                elif position == -1:
                    if z <= 0:
                        entry_ts = z_score.index[entry_idx]
                        duration_hrs = (ts - entry_ts).total_seconds() / 3600.0
                        all_candidates.append({
                            'pair': pair, 'time': entry_ts, 'price': market_price.iloc[entry_idx], 'type': 'SELL', 
                            'tp': 1000, 'sl': 1000, 'timeout_hours': max(1.0, duration_hrs), 'strat': 'IRS',
                            'yyyymm': entry_ts.strftime('%Y%m')
                        })
                        position = 0
        
        # Evaluate
        if all_candidates:
            # Use precompute trade outcomes from simulation engine
            pass # We need to import precompute... assuming it handles slippage
            # Since 'precompute_trade_outcomes' calculates exit based on TP/SL or Timeout
            # Here 'timeout_hours' is the EXACT duration held until Z crossed 0.
            # So the simulation will exit at that time.
            
            results = precompute_trade_outcomes(all_candidates)
            if results:
                res_df = pd.DataFrame(results)
                res_df['net_pnl'] = res_df['gross_pnl_bps'] - 0.5 # Commission
                
                total_alpha = res_df['net_pnl'].sum()
                count = len(res_df)
                avg_bps = res_df['net_pnl'].mean()
                win_rate = (res_df['net_pnl'] > 0).mean()
                
                max_dd = 0
                cum_pnl = res_df.sort_values('time')['net_pnl'].cumsum()
                if not cum_pnl.empty:
                    peak = cum_pnl.expanding().max()
                    dd = cum_pnl - peak
                    max_dd = dd.min()
                
                # Win/Loss Stats
                wins = res_df[res_df['net_pnl'] > 0]
                losses = res_df[res_df['net_pnl'] <= 0]
                avg_win = wins['net_pnl'].mean() if not wins.empty else 0
                avg_loss = losses['net_pnl'].mean() if not losses.empty else 0
                
                print(f"  Total Trades: {count}")
                print(f"  Total Alpha:  {total_alpha:,.0f} BPS")
                print(f"  Avg BPS/Trade: {avg_bps:.1f}")
                print(f"  Win Rate:     {win_rate:.1%}")
                print(f"  Avg Win:      {avg_win:.1f} BPS")
                print(f"  Avg Loss:     {avg_loss:.1f} BPS")
                print(f"  Max Drawdown: {max_dd:.0f} BPS")
                print(f"  W/L Ratio:    {abs(avg_win/avg_loss) if avg_loss != 0 else 0:.2f}")

if __name__ == "__main__":
    simulate_irs()
if __name__ == "__main__":
    simulate_irs()
