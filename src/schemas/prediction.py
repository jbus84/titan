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
        extra = "allow" # Allow extra fields for Wave 2 and Lags

class OHLCBar(BaseModel):
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float

class PredictionRequest(BaseModel):
    pair: str = Field(..., example="EURUSD")
    timestamp: datetime = Field(..., description="Time of signal generation (UTC)")
    
    # Either Features OR History must be provided
    features: Optional[TitanFeatures] = None
    history: Optional[List[OHLCBar]] = Field(None, description="Recent 15m OHLC bars (Min 200)")
    
    check_news: bool = Field(True, description="Whether to apply News Filter check")
    current_time: Optional[datetime] = Field(None, description="Current bar time for news filter check")

    @validator('history')
    def validate_input(cls, v, values):
        if v is None and values.get('features') is None:
            raise ValueError('Must provide either features or history')
        return v

class TradeParams(BaseModel):
    tp_bps: float = Field(..., description="Take Profit in Basis Points")
    sl_bps: float = Field(..., description="Stop Loss in Basis Points")
    time_limit_mins: int = Field(120, description="Time Exit (Minutes)")

class SignalDetail(BaseModel):
    model_name: str
    signal: Literal["BUY", "SELL", "HOLD"]
    probability: float
    trade_params: Optional[TradeParams] = None

class PredictionResponse(BaseModel):
    pair: str
    timestamp: datetime
    buy_prob: float = Field(..., description="Legacy: Max Buy Prob")
    sell_prob: float = Field(..., description="Legacy: Max Sell Prob")
    signal: Literal["BUY", "SELL", "HOLD"] = Field(..., description="Legacy: Primary Decision")
    
    # Execution Parameters (Only present if Signal != HOLD)
    trade_params: Optional[TradeParams] = None
    
    # New: Parallel Ensemble Signals
    ensemble_signals: List[SignalDetail] = Field(default_factory=list, description="List of all independent model signals")
    
    # Metadata
    news_restricted: bool = Field(False, description="True if blocked by NFP/CPI/FOMC")
    threshold_used: float = Field(..., description="Legacy: Threshold")
    model_version: str = Field("v2.1.0-Ensemble", description="Model Version")
