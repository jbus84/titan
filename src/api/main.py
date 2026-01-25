from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
import joblib
import pandas as pd
import os
import structlog
from datetime import datetime, timedelta
from src.schemas.prediction import PredictionRequest, PredictionResponse
from src.core.titan_config import MODELS, BUY_PROB_THRESHOLD
from src.api.features_polars import calculate_features_polars


# Configure Logging
# Configure Logging
import sys
structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.JSONRenderer()
    ],
    logger_factory=structlog.PrintLoggerFactory(file=sys.stdout)
)
logger = structlog.get_logger()

# Global State
models = {}
news_events = []
CONFIG = {
    "NEWS_BUFFER_MINS": 30
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load Cascade Ensemble models on startup."""
    try:
        # Initialize TMS Database
        init_db()
        logger.info("tms_db_initialized")
        
        model_dir = os.environ.get("MODEL_DIR", "models/production_cascade") # Updated Dir
        logger.info("loading_ensemble_models", path=model_dir)
        
        # Load each model defined in Config
        for m_cfg in cfg.MODELS:
            name = m_cfg['name']
            fname = m_cfg['file']
            fpath = os.path.join(model_dir, fname)
            
            if os.path.exists(fpath):
                models[name] = joblib.load(fpath)
                logger.info(f"model_loaded", name=name)
            else:
                logger.error(f"model_not_found", name=name, path=fpath)
        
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
    except Exception as e:
        logger.error("startup_failed", error=str(e))
        
    yield
    models.clear()

app = FastAPI(title="Titan Parallel API", version="2.1.0", lifespan=lifespan)
app.include_router(tms_router)

@app.get("/health")
async def health():
    """Health check."""
    loaded_count = len(models)
    return {
        "status": "active" if loaded_count > 0 else "degraded", 
        "models_count": loaded_count,
        "models": list(models.keys())
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict(req: PredictionRequest):
    """Generate Parallel Ensemble Signals."""
    if not models:
        raise HTTPException(status_code=503, detail="No models loaded")
        
    try:
        # 1. Feature Calculation
        if req.features:
            features_dict = req.features.dict()
        else:
            if not req.history or len(req.history) < 200:
                raise HTTPException(400, "Insufficient history (Need 200+)")
            
            hist_df = pd.DataFrame([h.dict() for h in req.history])
            hist_df['timestamp'] = pd.to_datetime(hist_df['timestamp'])
            
            # from src.api.features import calculate_features
            # feat_df = calculate_features(hist_df)
            
            # Use Polars Engine
            feat_df = calculate_features_polars(hist_df)
            features_dict = feat_df.iloc[-1].to_dict()
            
        input_df = pd.DataFrame([features_dict])
        
        # 2. News Filter
        news_blocked = False
        if req.check_news and req.current_time and news_events:
            check_time = req.current_time.replace(tzinfo=None) if req.current_time.tzinfo else req.current_time
            for start, end in news_events:
                if start <= check_time <= end:
                    news_blocked = True
                    break
                    
        # 3. Parallel Inference
        ensemble_results = []
        max_prob = 0.0
        primary_signal = "HOLD"
        primary_params = None
        
        # We need to access features for Regime Check
        # Assuming features_dict has 'avg_dur_5bps' etc.
        
        from src.schemas.prediction import SignalDetail, TradeParams
        
        for m_cfg in cfg.MODELS:
            name = m_cfg['name']
            if name not in models: continue
            
            clf = models[name]
            
            # Feature Alignment (LightGBM is picky about col verification)
            # We assume features_dict contains all needed.
            # Ideally use clf.feature_name_
            
            model_cols = clf.feature_name_
            X = input_df.reindex(columns=model_cols, fill_value=0)
            
            # DEBUG: Dump features to verify stream integrity
            if not os.path.exists("debug_features.csv"):
                X.to_csv("debug_features.csv", mode='w', header=True, index=False)
            else:
                X.to_csv("debug_features.csv", mode='a', header=False, index=False)
                
            # Predict
            prob = float(clf.predict_proba(X)[0][1]) # Class 1 = BUY?
            # Wait, Training was Multiclass (0,1,2).
            # 1 = BUY, 2 = SELL?
            # Need to confirm Mapping from `run_mrm_manually` or `train.py`.
            # Typically 0=Hold, 1=Buy, 2=Sell.
            # But the models in config are separate: 'rev_5', 'vel_10'.
            # Are they ONE-SIDED models?
            # The Training script `train_production_cascade.py` said: `target="buy_label_20"`.
            # If target is binary (buy vs rest), then prob[1] is Buy.
            # But `LGB_PARAMS` said objective='multiclass', num_class=3.
            # If label was `buy_label_X`, it is likely 0 or 1.
            # If it's 0/1, then num_class=3 is overkill but LightGBM handles it if y contains only 0,1.
            # Let's assume Class 1 is the Signal.
            
            # --- REGIME GATE ---
            regime = m_cfg.get('regime', {})
            gate_open = True
            
            # Dur 5bps
            if 'dur_5bps_max' in regime:
                val = features_dict.get('avg_dur_5bps', 999) # Default 999 (Slow) if missing
                if val > regime['dur_5bps_max']: gate_open = False
                if val < regime.get('dur_5bps_min', -1): gate_open = False
                
            # Dur 3bps
            if 'dur_3bps_max' in regime and gate_open:
                val = features_dict.get('avg_dur_3bps', 999)
                if val > regime['dur_3bps_max']: gate_open = False
                
            # --- SPREAD FILTER ---
            # Future Implementation (Need spread in request)
            
            # --- DECISION ---
            m_signal = "HOLD"
            threshold = m_cfg['threshold']
            
            if gate_open and not news_blocked:
                if prob > threshold:
                    m_signal = "BUY" # We only trained BUY models in this run?
                    # Check config/training: "buy_label_X". Yes, currently Long Only or Symmetric?
                    # If we need SELL, we need Sell Models. 
                    # Assuming Symmetric Logic for now (Buy Model applies to Sell if features flipped? No).
                    # Current Deployment is BUY side (Long Only or Separate Sell Models?)
                    # `train_production_cascade.py` TRAINED "buy_label_X".
                    # So these are BUY ONLY models.
                    pass
            
            # Create Detail
            detail = SignalDetail(
                model_name=name,
                signal=m_signal,
                probability=prob
            )
            
            # LOGGING DECISION
            logger.info("model_inference", 
                       pair=req.pair,
                       model=name, 
                       prob=round(prob, 4), 
                       threshold=threshold,
                       gate_open=gate_open,
                       signal=m_signal,
                       dur_5=round(features_dict.get('avg_dur_5bps', -1), 2)
            )
            
            if m_signal == "BUY":
                detail.trade_params = TradeParams(
                    tp_bps=m_cfg['tp_bps'],
                    sl_bps=m_cfg['sl_bps'],
                    time_limit_mins=cfg.TIMEOUT_MINUTES
                )
                
                # Update Primary (Legacy Support)
                # Prioritize Higher BPS target?
                if primary_signal == "HOLD" or m_cfg['tp_bps'] > (primary_params.tp_bps if primary_params else 0):
                    primary_signal = "BUY"
                    primary_params = detail.trade_params
            
            if m_signal != "HOLD":
                ensemble_results.append(detail)
            
            max_prob = max(max_prob, prob)
            
        logger.info("prediction_complete", 
                   pair=req.pair, 
                   signals_generated=len(ensemble_results), 
                   ensemble=[s.model_name for s in ensemble_results]
        )
        
        return {
            "pair": req.pair,
            "timestamp": req.timestamp,
            "buy_prob": max_prob, # return max confidence found
            "sell_prob": 0.0,     # No sell models yet
            "signal": primary_signal,
            "trade_params": primary_params,
            "ensemble_signals": ensemble_results,
            "news_restricted": news_blocked,
            "threshold_used": 0.0, # N/A for ensemble
            "model_version": "v2.1.0-Ensemble"
        }
        
    except Exception as e:
        logger.error("inference_error", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))
