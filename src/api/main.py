from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
import joblib
import pandas as pd
import os
import structlog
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
CONFIG = {
    "THRESHOLD": 0.65
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup."""
    try:
        model_dir = os.environ.get("MODEL_DIR", "models")
        buy_path = os.path.join(model_dir, "prod_buy.joblib")
        sell_path = os.path.join(model_dir, "prod_sell.joblib")
        
        logger.info("loading_models", path=model_dir)
        
        if os.path.exists(buy_path):
            models['buy'] = joblib.load(buy_path)
            models['sell'] = joblib.load(sell_path)
            # Log feature names for debugging
            logger.info("models_loaded", 
                       buy_features=models['buy'].feature_name_,
                       sell_features=models['sell'].feature_name_)
        else:
            logger.error("model_files_not_found", path=buy_path)
            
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
            
        input_df = pd.DataFrame([features_dict])
        
        # Align Features
        expected_cols = models['buy'].feature_name_
        X = input_df.reindex(columns=expected_cols, fill_value=0)
        
        # 2. News Filter Check (Pre-Flight)
        news_blocked = False
        if req.check_news:
            # Lazy Load News Filter/Calendar? Or Global?
            # Ideally Global. For now, simple check.
            pass # TODO: Load NewsFilter once on startup
            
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
                time_limit_mins=120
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
