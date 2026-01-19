import pandas as pd
import pandas_ta as ta
import numpy as np

def calculate_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Titan V2 Features from raw OHLC (15m bars).
    Input DF columns: ['timestamp', 'open', 'high', 'low', 'close', 'volume']
    
    Returns DF with added feature columns.
    """
    df = df.copy()
    
    # Ensure sorted
    if 'timestamp' in df.columns:
        df = df.sort_values('timestamp')
        
    close = df['close']
    
    # 1. Volatility (StdDev of changes)
    # vol_1h (4 bars): Rolling Std of returns * 10000? 
    # Or Log Returns? Common practice: pct_change().rolling(4).std()
    # Let's approximate based on typical "vol" features.
    
    df['ret_1'] = close.pct_change()
    
    # vol_1h: 4 bars (1 hour)
    df['vol_1h'] = df['ret_1'].rolling(4).std() * 10000 # Convert to BPS scale approx
    
    # vol_4h: 16 bars
    df['vol_4h'] = df['ret_1'].rolling(16).std() * 10000
    
    # vol_24h: 96 bars
    df['vol_24h'] = df['ret_1'].rolling(96).std() * 10000

    # 2. ROC (Rate of Change)
    # roc_1h: (Close - Close_4) / Close_4
    df['roc_1h'] = close.pct_change(4) * 100
    df['roc_4h'] = close.pct_change(16) * 100
    
    # 3. RSI
    df['rsi_14'] = ta.rsi(close, length=14)
    
    # 4. SMA Distance (in BPS)
    # Handle case where insufficient history for SMA
    sma_50 = ta.sma(close, length=50)
    sma_200 = ta.sma(close, length=200)
    
    # If ta.sma returns None (insufficient data), replace with NaN series
    if sma_50 is None:
        sma_50 = pd.Series([np.nan]*len(df), index=df.index)
    if sma_200 is None: 
        sma_200 = pd.Series([np.nan]*len(df), index=df.index)
        
    df['dist_sma50'] = (close - sma_50) / sma_50 * 10000
    df['dist_sma200'] = (close - sma_200) / sma_200 * 10000

    # 5. Range (High - Low)
    df['range_1h'] = (df['high'].rolling(4).max() - df['low'].rolling(4).min()) / close * 10000
    
    # 6. ATR
    df['atr_14'] = ta.atr(df['high'], df['low'], close, length=14)
    
    # 7. RV (Realized Volatility) 15m
    # Simple approx: (High - Low) / Close
    df['rv_15m'] = (df['high'] - df['low']) / close * 10000
    
    return df
