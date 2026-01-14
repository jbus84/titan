import polars as pl
import numpy as np

def check_corrs():
    df = pl.read_parquet('data/enhanced_dataset.parquet')
    
    # Target: fwd_ret_10m (continuous) or binary_label
    # Use continuous for better signal check
    
    # Features need to be constructed again (lags)
    # Or just check Lag 0 correlations first
    
    feats = [
        'gc_close_ret', 'xau_close_ret', 'eur_close_ret', 'jpy_close_ret',
        'gc_pressure', 'xau_pressure',
        'basis_log', 'fx_impulse', 'vol_60m'
    ]
    
    # Compute base features again
    for col in ['gc_close', 'xau_close', 'eur_close', 'jpy_close']:
        if f'{col}_ret' not in df.columns:
            df = df.with_columns(pl.col(col).pct_change().fill_null(0).alias(f'{col}_ret'))
            
    print("Correlations with Forward Return (10m):")
    target = 'fwd_ret_10m'
    
    for f in feats:
        try:
            # Shift features by different lags?
            # Standard: Lag 0 vs Target
            corr = df.select(pl.corr(f, target)).item()
            print(f"{f} (Lag 0): {corr:.4f}")
            
            # Check Lag 1, 3, 5
            for l in [1, 3, 5]:
                 c = df.select(pl.corr(pl.col(f).shift(l), target)).item()
                 print(f"{f} (Lag {l}): {c:.4f}")
        except:
             pass

    # Autocorrelation of Returns
    print("\nAutocorrelation of Target:")
    for i in range(1, 11):
        c = df.select(pl.corr(target, pl.col(target).shift(i))).item()
        print(f"Lag {i}: {c:.4f}")
        
if __name__ == "__main__":
    check_corrs()
