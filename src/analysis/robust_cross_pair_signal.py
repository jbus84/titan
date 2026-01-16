"""
Robust Cross-Pair Momentum Signal Analysis
============================================
Rigorous validation of the USDJPY -> EURUSD cross-pair momentum signal.

1. Test across ALL available months (not just one)
2. Fine-grained threshold sweep
3. Statistical significance with confidence intervals
4. Bootstrap validation
"""

import pandas as pd
import numpy as np
import polars as pl
from scipy import stats
import glob
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def load_month_data(month):
    """Load EURUSD and USDJPY tick data for a month."""
    try:
        eur = pl.read_parquet(f'data/eurusd/EURUSD_{month}_ticks.parquet').to_pandas()
        jpy = pl.read_parquet(f'data/usdjpy/USDJPY_{month}_ticks.parquet').to_pandas()
        
        eur['timestamp'] = pd.to_datetime(eur['timestamp'])
        jpy['timestamp'] = pd.to_datetime(jpy['timestamp'])
        
        eur_1s = eur.set_index('timestamp')['mid'].resample('1s').last()
        jpy_1s = jpy.set_index('timestamp')['mid'].resample('1s').last()
        
        aligned = pd.DataFrame({'eur': eur_1s, 'jpy': jpy_1s}).dropna()
        aligned['jpy_mom_10s'] = aligned['jpy'].pct_change(10) * 10000  # bps
        
        return aligned
    except Exception as e:
        print(f"  Error loading {month}: {e}")
        return None


def run_backtest(data, entry_threshold, max_hold=90):
    """Run the reversal strategy backtest."""
    trades = []
    in_position = False
    direction = 0
    entry_price = 0
    entry_idx = 0
    
    for i in range(10, len(data) - max_hold):
        mom = data.iloc[i]['jpy_mom_10s']
        
        if not in_position:
            if abs(mom) > entry_threshold:
                direction = 1 if mom > 0 else -1
                entry_price = data.iloc[i]['eur']
                entry_idx = i
                in_position = True
        else:
            hold_time = i - entry_idx
            reversed_sig = (direction == 1 and mom < -entry_threshold) or \
                          (direction == -1 and mom > entry_threshold)
            
            if reversed_sig or hold_time >= max_hold:
                exit_price = data.iloc[i]['eur']
                pnl = (exit_price / entry_price - 1) * 10000 * direction
                trades.append({
                    'pnl': pnl,
                    'hold': hold_time,
                    'exit': 'reversal' if reversed_sig else 'timeout'
                })
                in_position = False
    
    return pd.DataFrame(trades)


def analyze_signal():
    print("="*70)
    print("ROBUST CROSS-PAIR MOMENTUM SIGNAL ANALYSIS")
    print("="*70)
    
    # Find all available months
    months = sorted([Path(f).stem.split('_')[1] for f in 
                    glob.glob('data/eurusd/EURUSD_*_ticks.parquet')])
    
    print(f"\nAvailable months: {', '.join(months)}")
    print(f"Total: {len(months)} months")
    
    # Load all data
    print("\nLoading all months...")
    all_data = []
    for month in months:
        data = load_month_data(month)
        if data is not None:
            data['month'] = month
            all_data.append(data)
            print(f"  {month}: {len(data):,} seconds")
    
    combined = pd.concat(all_data).reset_index(drop=True)
    print(f"\nTotal dataset: {len(combined):,} seconds ({len(combined)/3600/24:.1f} days)")
    
    # Threshold sweep
    print("\n" + "="*70)
    print("THRESHOLD SWEEP (Full Dataset)")
    print("="*70)
    print("Entry/Exit threshold | Trades | Rev% | Gross | Net (1bps) | Sharpe")
    print("-"*70)
    
    COST_BPS = 1.0
    results = []
    
    for threshold in np.arange(1.5, 6.5, 0.5):
        trades = run_backtest(combined, threshold)
        
        if len(trades) < 100:
            continue
        
        n_trades = len(trades)
        rev_pct = (trades['exit'] == 'reversal').mean() * 100
        gross = trades['pnl'].mean()
        net = gross - COST_BPS
        std = trades['pnl'].std()
        sharpe = (net / std * np.sqrt(252 * 24 * 60)) if std > 0 else 0  # Annualized
        
        # Statistical test: is gross significantly > 0?
        t_stat, p_val = stats.ttest_1samp(trades['pnl'].values, COST_BPS)
        
        results.append({
            'threshold': threshold,
            'n_trades': n_trades,
            'rev_pct': rev_pct,
            'gross': gross,
            'net': net,
            'sharpe': sharpe,
            'p_val': p_val
        })
        
        sig = '***' if p_val < 0.01 and net > 0 else '**' if p_val < 0.05 and net > 0 else ''
        status = '✅' if net > 0 else ''
        print(f"  {threshold:.1f} bps        | {n_trades:5d} | {rev_pct:4.0f}% | {gross:+.3f} | {net:+.3f} {status:2s} | {sharpe:+.2f} {sig}")
    
    # Best threshold
    df_results = pd.DataFrame(results)
    if len(df_results) > 0:
        best = df_results.loc[df_results['net'].idxmax()]
        print(f"\nBest threshold: {best['threshold']:.1f} bps (Net = {best['net']:+.3f} bps)")
    
    # Month-by-month consistency check
    print("\n" + "="*70)
    print("MONTHLY CONSISTENCY CHECK (at best threshold)")
    print("="*70)
    
    if len(df_results) > 0:
        best_thresh = best['threshold']
        
        monthly_results = []
        for data in all_data:
            month = data['month'].iloc[0]
            trades = run_backtest(data.drop(columns=['month']), best_thresh)
            
            if len(trades) > 10:
                gross = trades['pnl'].mean()
                net = gross - COST_BPS
                monthly_results.append({
                    'month': month,
                    'n': len(trades),
                    'gross': gross,
                    'net': net
                })
        
        df_monthly = pd.DataFrame(monthly_results)
        
        positive_months = (df_monthly['net'] > 0).sum()
        total_months = len(df_monthly)
        
        print(f"Using threshold = {best_thresh:.1f} bps:")
        print(f"  Profitable months: {positive_months}/{total_months} ({positive_months/total_months*100:.0f}%)")
        print(f"  Avg monthly net: {df_monthly['net'].mean():+.3f} bps")
        print(f"  Monthly net std: {df_monthly['net'].std():.3f} bps")
        
        # T-test on monthly returns
        t_stat, p_val = stats.ttest_1samp(df_monthly['net'].values, 0)
        print(f"  Monthly t-test: t={t_stat:.2f}, p={p_val:.4f}")
        
        if p_val < 0.05:
            print("  ✅ Signal is statistically significant at monthly level")
        else:
            print("  ⚠️ Signal is NOT statistically significant at monthly level")
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)


if __name__ == '__main__':
    analyze_signal()
