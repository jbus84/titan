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
        # Convert Features to DataFrame
        # Pydantic v2 uses model_dump(), v1 uses dict(). Assuming v1/compat or dict.
        # req.features is a Pydantic model. 
        # Using dict() is safe for simple models.
        features_dict = req.features.dict()
        input_df = pd.DataFrame([features_dict])
        
        # Align Features with Model Expectations
        # (Handle case where input has more or fewer features than trained model)
        expected_cols = models['buy'].feature_name_
        X = input_df.reindex(columns=expected_cols, fill_value=0)
        
        # Inference
        buy_prob = float(models['buy'].predict_proba(X)[0][1])
        sell_prob = float(models['sell'].predict_proba(X)[0][1])
        
        # Decision Logic (Titan V2)
        threshold = CONFIG["THRESHOLD"]
        signal = "HOLD"
        
        if buy_prob >= threshold and sell_prob >= threshold:
            # Conflict: Pick stronger
            if buy_prob >= sell_prob:
                signal = "BUY"
            else:
                signal = "SELL"
        elif buy_prob >= threshold:
            signal = "BUY"
        elif sell_prob >= threshold:
            signal = "SELL"
            
        # Log Prediction
        logger.info("prediction_generated", 
                   pair=req.pair, 
                   buy=buy_prob, 
                   sell=sell_prob, 
                   signal=signal)
        
        return {
            "pair": req.pair,
            "timestamp": req.timestamp,
            "buy_prob": buy_prob,
            "sell_prob": sell_prob,
            "signal": signal,
            "threshold_used": threshold,
            "news_restricted": False, # Future Integration
            "model_version": "v2.0.0"
        }
        
    except Exception as e:
        logger.error("inference_error", error=str(e))
        raise HTTPException(status_code=500, detail="Inference Failed")
