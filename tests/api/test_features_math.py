import pandas as pd
import numpy as np
from src.api.features import calculate_features

def test_vol_1h_calculation():
    """Verify vol_1h matches logic: Rolling Std of Returns * 10000."""
    # Create valid returns
    closes = [1.0000, 1.0010, 1.0020, 1.0010, 1.0000] # 5 points
    df = pd.DataFrame({'timestamp': pd.date_range('2021-01-01', periods=5),
                       'close': closes, 'high': closes, 'low': closes, 'open': closes, 'volume': 1})
    
    # Calculate manully
    # Returns: [NaN, 0.001, 0.001, -0.001, -0.001] approx
    # Last 4 returns: 0.001, 0.001, -0.001, -0.001?
    # No, pct_change is (Current - Prev)/Prev.
    # 1 -> 1.0010 = +0.001
    
    res = calculate_features(df)
    vol_1h_algo = res['vol_1h'].iloc[-1]
    
    # Manual
    rets = df['close'].pct_change()
    # Last 4 returns including current? 
    # rolling(4) includes current row.
    manual_std = rets.tail(4).std() * 10000
    
    print(f"Algo: {vol_1h_algo}, Manual: {manual_std}")
    assert np.isclose(vol_1h_algo, manual_std, rtol=1e-5)

def test_roc_1h_calculation():
    """Verify roc_1h matches logic: (Close - Close_4prev)/Close_4prev * 100."""
    closes = [100, 101, 102, 103, 104] 
    # Index 4 (104). Prev 4 is Index 0 (100).
    # ROC (4 bars = 1h) = (104 - 100)/100 * 100 = 4.0
    
    df = pd.DataFrame({'timestamp': pd.date_range('2021-01-01', periods=5),
                       'close': closes, 'high': closes, 'low': closes, 'open': closes, 'volume': 1})
    
    res = calculate_features(df)
    roc_algo = res['roc_1h'].iloc[-1]
    
    manual = (104 - 100)/100 * 100
    
    assert np.isclose(roc_algo, manual, rtol=1e-5)
