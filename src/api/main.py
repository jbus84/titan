from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
import joblib
import pandas as pd
import os
import structlog
from datetime import datetime, timedelta
from src.schemas.prediction import PredictionRequest, PredictionResponse

# Configure Logging
structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.JSONRenderer()
    ]
)
logger = structlog.get_logger()

# Global State
models = {}
news_events = []  # List of (start_time, end_time) tuples for blackout windows
CONFIG = {
    "THRESHOLD": 0.65,
    "NEWS_BUFFER_MINS": 30
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models and scaler on startup."""
    try:
        model_dir = os.environ.get("MODEL_DIR", "models")
        buy_path = os.path.join(model_dir, "prod_buy.joblib")
        sell_path = os.path.join(model_dir, "prod_sell.joblib")
        scaler_path = os.path.join(model_dir, "prod_scaler.joblib")
        
        logger.info("loading_models_and_scaler", path=model_dir)
        
        if os.path.exists(buy_path):
            models['buy'] = joblib.load(buy_path)
            models['sell'] = joblib.load(sell_path)
            
            if os.path.exists(scaler_path):
                models['scaler'] = joblib.load(scaler_path)
                logger.info("scaler_loaded")
            else:
                models['scaler'] = None
                logger.warn("scaler_not_found_legacy_mode")
                
            # Log feature names for debugging
            logger.info("models_loaded", 
                       buy_features=models['buy'].feature_name_,
                       sell_features=models['sell'].feature_name_)
        else:
            logger.error("model_files_not_found", path=buy_path)
        
        # Load News Calendar
        news_path = os.environ.get("NEWS_CALENDAR", "data/news_calendar_2025.csv")
        if os.path.exists(news_path):
            try:
                news_df = pd.read_csv(news_path)
                news_df['timestamp'] = pd.to_datetime(news_df['timestamp'])
                buffer = timedelta(minutes=CONFIG["NEWS_BUFFER_MINS"])
                for _, row in news_df.iterrows():
                    evt_time = row['timestamp'].to_pydatetime()
                    if evt_time.tzinfo:
                        evt_time = evt_time.replace(tzinfo=None)
                    news_events.append((evt_time - buffer, evt_time + buffer))
                logger.info("news_calendar_loaded", events=len(news_events))
            except Exception as e:
                logger.warn("news_calendar_failed", error=str(e))
        else:
            logger.warn("news_calendar_not_found", path=news_path)
            
    except Exception as e:
        logger.error("model_load_failed", error=str(e))
        
    yield
    models.clear()

app = FastAPI(title="Titan Signal API", version="2.0.0", lifespan=lifespan)

@app.get("/health")
async def health():
    """Health check."""
    loaded = 'buy' in models and 'sell' in models
    return {
        "status": "active" if loaded else "degraded", 
        "models_loaded": loaded
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict(req: PredictionRequest):
    """Generate Trading Signal."""
    if 'buy' not in models:
        raise HTTPException(status_code=503, detail="Models not loaded")
        
    try:
        # 1. Feature Engineering
        if req.features:
            features_dict = req.features.dict()
        else:
            # Compute from History
            if not req.history or len(req.history) < 200:
                raise HTTPException(400, "Insufficient history for feature calculation (Need 200+)")
            
            # Convert to DF
            hist_df = pd.DataFrame([h.dict() for h in req.history])
            hist_df['timestamp'] = pd.to_datetime(hist_df['timestamp'])
            
            # Compute
            from src.api.features import calculate_features
            feat_df = calculate_features(hist_df)
            
            # Use last row
            features_dict = feat_df.iloc[-1].to_dict()
            logger.info("features_calculated", features=features_dict) # ADDED LOGGING
            
        input_df = pd.DataFrame([features_dict])
        
        # Align Features
        expected_cols = models['buy'].feature_name_
        X = input_df.reindex(columns=expected_cols, fill_value=0)
        
        # Apply Scaling if available
        if models.get('scaler'):
            X_scaled = models['scaler'].transform(X)
            X = pd.DataFrame(X_scaled, columns=expected_cols)
            # Log first few scaled features to check calibration
            scaled_dict = X.iloc[0].to_dict()
            logger.info("features_scaled", 
                        vol_1h=scaled_dict.get('vol_1h'), 
                        rsi_14=scaled_dict.get('rsi_14'),
                        dist_50=scaled_dict.get('dist_sma50'))
            
        # 2. News Filter Check (Pre-Flight)
        news_blocked = False
        if req.check_news and req.current_time and news_events:
            check_time = req.current_time
            if check_time.tzinfo:
                check_time = check_time.replace(tzinfo=None)
            for start, end in news_events:
                if start <= check_time <= end:
                    news_blocked = True
                    logger.info("news_blocked", time=check_time, window_start=start, window_end=end)
                    break
            
        # 3. Inference
        buy_prob = float(models['buy'].predict_proba(X)[0][1])
        sell_prob = float(models['sell'].predict_proba(X)[0][1])
        
        # 4. Decision Logic
        threshold = CONFIG["THRESHOLD"]
        signal = "HOLD"
        
        if buy_prob >= threshold and sell_prob >= threshold:
            if buy_prob >= sell_prob:
                signal = "BUY"
            else:
                signal = "SELL"
        elif buy_prob >= threshold:
            signal = "BUY"
        elif sell_prob >= threshold:
            signal = "SELL"
            
        # 5. Trade Params (If Signal)
        trade_params = None
        if signal != "HOLD":
            from src.schemas.prediction import TradeParams
            trade_params = TradeParams(
                tp_bps=10.0,
                sl_bps=40.0,
                time_limit_mins=240  # 4 hours - matches MRM tick simulation
            )
            
        return {
            "pair": req.pair,
            "timestamp": req.timestamp,
            "buy_prob": buy_prob,
            "sell_prob": sell_prob,
            "signal": signal,
            "trade_params": trade_params,
            "threshold_used": threshold,
            "news_restricted": news_blocked,
            "model_version": "v2.0.0"
        }
        
    except Exception as e:
        logger.error("inference_error", error=str(e))
        raise HTTPException(status_code=500, detail=f"Inference Failed: {str(e)}")
