from pydantic import BaseModel, Field, validator
from datetime import datetime
from typing import Dict, List, Optional, Union, Literal

class TitanFeatures(BaseModel):
    """
    Core features required by the Titan LightGBM Models.
    Derived from 15m OHLC data.
    """
    vol_1h: float = Field(..., description="1-hour Volatility")
    vol_4h: float = Field(..., description="4-hour Volatility")
    vol_24h: float = Field(..., description="24-hour Volatility")
    roc_1h: float = Field(..., description="1-hour Rate of Change")
    roc_4h: float = Field(..., description="4-hour Rate of Change")
    rsi_14: float = Field(..., description="RSI 14-period")
    dist_sma50: float = Field(..., description="Distance from SMA 50")
    dist_sma200: float = Field(..., description="Distance from SMA 200")
    rv_15m: float = Field(..., description="Realized Volatility 15m")
    range_1h: float = Field(..., description="1-hour Range")
    atr_14: float = Field(..., description="ATR 14-period")

    class Config:
        extra = "ignore" # Allow extra fields but ignore them

class PredictionRequest(BaseModel):
    pair: str = Field(..., example="EURUSD")
    timestamp: datetime = Field(..., description="Time of signal generation (UTC)")
    features: TitanFeatures
    check_news: bool = Field(True, description="Whether to apply News Filter check")

class PredictionResponse(BaseModel):
    pair: str
    timestamp: datetime
    buy_prob: float = Field(..., description="Probability of Buy Signal")
    sell_prob: float = Field(..., description="Probability of Sell Signal")
    signal: Literal["BUY", "SELL", "HOLD"] = Field(..., description="Final Decision")
    
    # Metadata
    news_restricted: bool = Field(False, description="True if blocked by NFP/CPI/FOMC")
    threshold_used: float = Field(..., description="Probability Threshold")
    model_version: str = Field("v2.0.0", description="Model Version")
