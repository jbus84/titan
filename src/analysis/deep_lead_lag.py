"""
Deep Lead-Lag Analysis: Gold and AUDUSD
=========================================
For the two assets with significant signals, understand:
1. Who leads (futures or spot)?
2. At what lag is the signal strongest?
3. How long does the correlation persist?
4. Is it directional (up moves vs down moves)?
"""

import pandas as pd
import numpy as np
import polars as pl
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

def load_asset(path, name):
    """Load aligned data."""
    try:
        df = pl.read_parquet(path).sort('timestamp').to_pandas()
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.set_index('timestamp')
        df['fut_ret'] = df['futures_close'].pct_change()
        df['spot_ret'] = df['spot_close'].pct_change()
        return df, name
    except Exception as e:
        print(f"Error loading {name}: {e}")
        return None, name


def analyze_lead_lag_detailed(df, name, max_lag=30):
    """Detailed lead-lag analysis."""
    print(f"\n{'='*70}")
    print(f"DEEP LEAD-LAG ANALYSIS: {name}")
    print(f"{'='*70}")
    
    fut_ret = df['fut_ret'].dropna().values
    spot_ret = df['spot_ret'].dropna().values
    
    n = min(len(fut_ret), len(spot_ret))
    fut_ret = fut_ret[:n]
    spot_ret = spot_ret[:n]
    
    # --- 1. WHO LEADS? ---
    print("\n--- 1. WHO LEADS? ---")
    print("Testing: Does lagged X predict current Y?")
    print("\nFutures predicting Spot (Futures Leads):")
    
    fut_leads_results = []
    for lag in [1, 2, 3, 5, 10, 15, 20, 30]:
        if lag >= n:
            continue
        X = fut_ret[:-lag]
        y = spot_ret[lag:]
        slope, intercept, r_value, p_value, std_err = stats.linregress(X, y)
        sig = "***" if p_value < 0.01 else "**" if p_value < 0.05 else "*" if p_value < 0.1 else ""
        print(f"  Lag {lag:2d}m: β={slope*10000:+7.2f}bps, R²={r_value**2:.6f}, p={p_value:.4f} {sig}")
        fut_leads_results.append({'lag': lag, 'r2': r_value**2, 'p': p_value, 'beta': slope})
    
    print("\nSpot predicting Futures (Spot Leads):")
    spot_leads_results = []
    for lag in [1, 2, 3, 5, 10, 15, 20, 30]:
        if lag >= n:
            continue
        X = spot_ret[:-lag]
        y = fut_ret[lag:]
        slope, intercept, r_value, p_value, std_err = stats.linregress(X, y)
        sig = "***" if p_value < 0.01 else "**" if p_value < 0.05 else "*" if p_value < 0.1 else ""
        print(f"  Lag {lag:2d}m: β={slope*10000:+7.2f}bps, R²={r_value**2:.6f}, p={p_value:.4f} {sig}")
        spot_leads_results.append({'lag': lag, 'r2': r_value**2, 'p': p_value, 'beta': slope})
    
    # Find best
    best_fut = min(fut_leads_results, key=lambda x: x['p']) if fut_leads_results else None
    best_spot = min(spot_leads_results, key=lambda x: x['p']) if spot_leads_results else None
    
    print("\n--- LEADER DETERMINATION ---")
    if best_fut and best_spot:
        if best_fut['p'] < best_spot['p']:
            print(f"✅ FUTURES LEADS at lag {best_fut['lag']}m (p={best_fut['p']:.4f})")
        else:
            print(f"✅ SPOT LEADS at lag {best_spot['lag']}m (p={best_spot['p']:.4f})")
    
    # --- 2. CORRELATION DECAY ---
    print("\n--- 2. CORRELATION DECAY (How long does signal last?) ---")
    print("Cross-correlation at various lags:")
    
    correlations = []
    for lag in range(0, min(61, n)):
        if lag == 0:
            corr = np.corrcoef(fut_ret, spot_ret)[0, 1]
        else:
            corr = np.corrcoef(fut_ret[:-lag], spot_ret[lag:])[0, 1]
        correlations.append(corr)
    
    correlations = np.array(correlations)
    
    # Find where correlation drops to 50% of peak
    peak_corr = correlations[1] if len(correlations) > 1 else correlations[0]  # Lag 1 is often peak
    half_life = None
    for i, c in enumerate(correlations[1:], 1):
        if abs(c) < abs(peak_corr) * 0.5:
            half_life = i
            break
    
    print(f"  Lag  0m: {correlations[0]:.4f} (contemporaneous)")
    print(f"  Lag  1m: {correlations[1]:.4f}")
    print(f"  Lag  2m: {correlations[2]:.4f}")
    print(f"  Lag  5m: {correlations[5]:.4f}")
    print(f"  Lag 10m: {correlations[10]:.4f}")
    print(f"  Lag 30m: {correlations[30]:.4f}" if len(correlations) > 30 else "")
    print(f"  Lag 60m: {correlations[60]:.4f}" if len(correlations) > 60 else "")
    
    if half_life:
        print(f"\n  Half-life: ~{half_life} minutes (correlation drops to 50% of peak)")
    else:
        print(f"\n  Half-life: >60 minutes (correlation persists)")
    
    # --- 3. DIRECTIONAL ASYMMETRY ---
    print("\n--- 3. DIRECTIONAL ASYMMETRY ---")
    print("Is the effect different for up vs down moves?")
    
    # Split by futures direction
    up_mask = fut_ret[:-1] > 0
    down_mask = fut_ret[:-1] < 0
    
    up_corr = np.corrcoef(fut_ret[:-1][up_mask], spot_ret[1:][up_mask])[0, 1] if up_mask.sum() > 100 else np.nan
    down_corr = np.corrcoef(fut_ret[:-1][down_mask], spot_ret[1:][down_mask])[0, 1] if down_mask.sum() > 100 else np.nan
    
    print(f"  After Futures UP:   corr = {up_corr:.4f} (n={up_mask.sum()})")
    print(f"  After Futures DOWN: corr = {down_corr:.4f} (n={down_mask.sum()})")
    
    if not np.isnan(up_corr) and not np.isnan(down_corr):
        if abs(up_corr) > abs(down_corr) * 1.5:
            print("  ➡️ Signal is STRONGER after UP moves")
        elif abs(down_corr) > abs(up_corr) * 1.5:
            print("  ➡️ Signal is STRONGER after DOWN moves")
        else:
            print("  ⚖️ Signal is roughly symmetric")
    
    return {
        'name': name,
        'fut_leads_best_lag': best_fut['lag'] if best_fut else None,
        'fut_leads_p': best_fut['p'] if best_fut else None,
        'spot_leads_best_lag': best_spot['lag'] if best_spot else None,
        'spot_leads_p': best_spot['p'] if best_spot else None,
        'half_life': half_life,
        'up_corr': up_corr,
        'down_corr': down_corr
    }


def main():
    print("="*70)
    print("DEEP LEAD-LAG ANALYSIS: GOLD & AUDUSD")
    print("="*70)
    
    assets = [
        ('data/aligned_futures_spot.parquet', 'GOLD'),
        ('data/aligned_aud_v2.parquet', 'AUDUSD'),
    ]
    
    results = []
    for path, name in assets:
        df, name = load_asset(path, name)
        if df is not None:
            r = analyze_lead_lag_detailed(df, name)
            results.append(r)
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    for r in results:
        print(f"\n{r['name']}:")
        if r['fut_leads_p'] and r['spot_leads_p']:
            if r['fut_leads_p'] < r['spot_leads_p']:
                print(f"  Leader: FUTURES (best lag: {r['fut_leads_best_lag']}m, p={r['fut_leads_p']:.4f})")
            else:
                print(f"  Leader: SPOT (best lag: {r['spot_leads_best_lag']}m, p={r['spot_leads_p']:.4f})")
        print(f"  Half-life: {r['half_life'] if r['half_life'] else '>60'} minutes")


if __name__ == '__main__':
    main()
