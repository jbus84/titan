"""
Trade Management Service - FastAPI Application.
"""
import os
import uuid
import httpx
import json
from datetime import datetime
from typing import Optional
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from .database import init_db, get_db_session
from .models import Trade, TradeStatus
from . import risk_monitor
from src.core.risk_engine import RiskEngine
import src.core.ftmo_config as cfg

# Prediction API URL (default localhost:8000)
PREDICTION_API_URL = os.getenv("PREDICTION_API_URL", "http://localhost:8000")

# Bar capture log file
BAR_CAPTURE_FILE = Path("data/ctrader_bars.jsonl")

router = APIRouter()

# --- Pydantic Models ---


# --- Pydantic Models ---

class SignalRequest(BaseModel):
    pair: str
    features: Optional[dict] = None
    history: Optional[list] = None  # List of dicts matching OHLCBar schema
    current_time: Optional[datetime] = None # For backtest sync
    bid: Optional[float] = None
    ask: Optional[float] = None


class SignalResponse(BaseModel):
    signal_id: str
    action: Optional[str]
    probability: float
    lot_size: float
    allowed: bool
    reason: Optional[str]
    trade_params: Optional[dict] = None # Ensure this exists


class TradeOpenRequest(BaseModel):
    signal_id: str
    entry_price: float
    lot_size: float
    open_time: Optional[datetime] = None # For backtest sync


class TradeOpenResponse(BaseModel):
    trade_id: str
    status: str


class TradeCloseRequest(BaseModel):
    trade_id: Optional[str] = None
    signal_id: Optional[str] = None
    exit_price: float
    pnl_usd: float
    close_time: Optional[datetime] = None # For backtest sync


class TradeCloseResponse(BaseModel):
    trade_id: str
    status: str
    pnl_usd: float


class TradeResponse(BaseModel):
    id: str
    pair: str
    side: str
    lot_size: float
    status: str
    entry_time: Optional[datetime]
    entry_price: Optional[float]
    exit_time: Optional[datetime]
    exit_price: Optional[float]
    pnl_usd: Optional[float]


class RiskStatusResponse(BaseModel):
    date: str
    start_equity: float
    current_equity: float
    daily_pnl: float
    total_pnl: float
    max_daily_drawdown: float
    trade_count: int
    daily_limit_remaining: float
    total_limit_remaining: float
    can_trade: bool


# --- Startup ---

# Startup moved to main.py


# --- Endpoints ---

@router.get("/health")
def health():
    return {"status": "ok", "service": "TMS"}


# @router.post("/signal", response_model=SignalResponse)
async def request_signal_deprecated(req: SignalRequest, db: Session = Depends(get_db_session)):
    """
    Request a trading signal. Calls Prediction API and checks risk limits.
    Allows concurrent BUY+SELL on same pair (hedging permitted by FTMO).
    """
    # Check risk limits first
    allowed, reason = risk_monitor.can_trade(db)
    if not allowed:
        print(f"RISK_REJECTED: {req.pair} - {reason}")
        return SignalResponse(
            signal_id=str(uuid.uuid4()),
            action=None,
            probability=0.0,
            lot_size=0.0,
            allowed=False,
            reason=reason
        )

    # Clause 7.5.3: Block non-tradable anchors (e.g. Oil)
    if not cfg.SYMBOLS.get(req.pair, {}).get('tradable', False):
        return SignalResponse(
            signal_id=str(uuid.uuid4()),
            action=None,
            probability=0.0,
            lot_size=0.0,
            allowed=False,
            reason=f"Asset {req.pair} is a non-tradable structural anchor."
        )

    # 1. Check for EXPIRED trades (time limit) - close any that have exceeded 4 hours
    now_time = req.current_time or datetime.utcnow()
    if now_time.tzinfo: now_time = now_time.replace(tzinfo=None)
    
    # FRIDAY MARKET CLOSE PROTECTION (matches MRM behavior - no weekend gaps)
    # Friday = weekday 4 (0=Monday, 4=Friday)
    is_friday = now_time.weekday() == 4
    print(f"DEBUG: {req.pair} Time Check - Now: {now_time}, Weekday: {now_time.weekday()} (Is Friday: {is_friday})")
    
    if is_friday:
        # Force close all open positions after 21:45 UTC (15 mins before market close)
        if now_time.hour >= 21 and now_time.minute >= 45:
            print(f"DEBUG: {req.pair} Friday Close Window Detected")
            open_positions = db.query(Trade).filter(
                Trade.pair == req.pair,
                Trade.status == TradeStatus.OPEN
            ).all()
            for pos in open_positions:
                print(f"FRIDAY_CLOSE: Force closing {pos.id} ({pos.side}) before weekend")
                return SignalResponse(
                    signal_id=pos.signal_id,
                    action="CLOSE",
                    probability=1.0,
                    lot_size=pos.lot_size,
                    allowed=True,
                    reason="Friday Market Close (Pre-Weekend)",
                    trade_params=None
                )
        
        # Block new entries after 20:00 UTC (need 2h for time limit before close)
        if now_time.hour >= 20:
            print(f"DEBUG: {req.pair} Friday Entry Block Engaged (>20:00 UTC)")
            return SignalResponse(
                signal_id=str(uuid.uuid4()),
                action=None,
                probability=0.0,
                lot_size=0.0,
                allowed=False,
                reason="Friday Trading Cutoff (20:00 UTC) - No Weekend Carry"
            )
    
    open_trades = db.query(Trade).filter(
        Trade.pair == req.pair, 
        Trade.status == TradeStatus.OPEN
    ).all()
    
    for existing_trade in open_trades:
        entry_time = existing_trade.entry_time
        # Skip trades without entry_time (PENDING trades not yet confirmed)
        if entry_time is None:
            continue
        if entry_time.tzinfo: entry_time = entry_time.replace(tzinfo=None)
        
        duration_mins = (now_time - entry_time).total_seconds() / 60.0
        
        # Time Limit Check (240 minutes = 4 hours) - matches MRM tick simulation
        if duration_mins > 240 or duration_mins < -15.0:
            reason_txt = "Time Limit Exceeded" if duration_mins > 240 else f"Time Paradox ({duration_mins:.1f}m)"
            print(f"DEBUG: Trade {existing_trade.id} ({existing_trade.side}) expired ({duration_mins:.1f}m). Sending CLOSE.")
            return SignalResponse(
                signal_id=existing_trade.signal_id,
                action="CLOSE",
                probability=1.0,
                lot_size=existing_trade.lot_size,
                allowed=True,
                reason=reason_txt,
                trade_params=None
            )
    
    # Log Spread for comparison with MRM
    if req.bid and req.ask:
        spread_bps = (req.ask - req.bid) / ((req.ask + req.bid) / 2.0) * 10000
        print(f"SPREAD_LOG: {req.pair} Bid={req.bid} Ask={req.ask} Spread={spread_bps:.2f} BPS")
    
    # Log history length for debugging
    hist_len = len(req.history) if req.history else 0
    print(f"DEBUG: {req.pair} History Length: {hist_len} | Current Time: {req.current_time}")
    
    # Capture bars to file for HistData comparison
    if req.history and hist_len > 0:
        try:
            last_bars = req.history[-5:]
            capture_entry = {
                "capture_time": datetime.utcnow().isoformat(),
                "pair": req.pair,
                "current_time": str(req.current_time),
                "last_bars": last_bars
            }
            with open(BAR_CAPTURE_FILE, "a") as f:
                f.write(json.dumps(capture_entry) + "\n")
        except Exception as e:
            print(f"WARN: Bar capture failed: {e}")

    # 2. Call Prediction API to get signal direction
    try:
        async with httpx.AsyncClient() as client:
            signal_time = datetime.utcnow().isoformat()
            if req.history and len(req.history) > 0:
                signal_time = req.history[-1]['timestamp']

            payload = {
                "pair": req.pair,
                "timestamp": signal_time,
                "check_news": True,
                "current_time": req.current_time.isoformat() if req.current_time else signal_time
            }
            if req.features:
                payload["features"] = req.features
            if req.history:
                payload["history"] = req.history
            
            resp = await client.post(
                f"{PREDICTION_API_URL}/predict",
                json=payload,
                timeout=10.0
            )
            
            if resp.status_code == 200:
                data = resp.json()
                buy_prob = data.get("buy_prob", 0.0)
                sell_prob = data.get("sell_prob", 0.0)
                print(f"DEBUG: {req.pair} Model Odds: BUY={buy_prob:.4f} SELL={sell_prob:.4f}")
                trade_params = data.get("trade_params")
            else:
                print(f"ERROR: Prediction API Failed {resp.status_code}: {resp.text}")
                buy_prob = 0.0
                sell_prob = 0.0
                trade_params = None

    except Exception as e:
        return SignalResponse(
            signal_id=str(uuid.uuid4()),
            action=None,
            probability=0.0,
            lot_size=0.0,
            allowed=False,
            reason=f"Prediction API error: {str(e)}",
            trade_params=None
        )
    
    # Check if news restricted, reject signal if so
    if data.get("news_restricted", False):
        print(f"NEWS_BLOCKED: {req.pair} - High impact event window at {now_time}")
        return SignalResponse(
            signal_id=str(uuid.uuid4()),
            action=None,
            probability=0.0,
            lot_size=0.0,
            allowed=False,
            reason="News Filter: High Impact Event (NFP/FOMC/CPI)",
            trade_params=None
        )
    
    # Determine signal direction
    api_signal = data.get("signal", "HOLD")
    print(f"DEBUG: {req.pair} Processing API Signal: {api_signal} (Max Prob: {max(buy_prob, sell_prob):.4f})")
    
    # DYNAMIC RISK NORMALIZATION (Phase 95)
    LOT_SIZE = RiskEngine.get_lot_size(req.pair)
    
    signal_id = str(uuid.uuid4())
    
    if api_signal == "BUY":
        action = "BUY"
        probability = buy_prob
    elif api_signal == "SELL":
        action = "SELL"
        probability = sell_prob
    else:
        return SignalResponse(
            signal_id=signal_id,
            action=None,
            probability=max(buy_prob, sell_prob),
            lot_size=0.0,
            allowed=True,
            reason="No signal (below threshold)",
            trade_params=None
        )
    
    # 3. Check for SAME-SIDE open trade (allow hedging: BUY+SELL concurrent OK)
    same_side_trade = db.query(Trade).filter(
        Trade.pair == req.pair,
        Trade.side == action,  # Only check SAME direction
        Trade.status == TradeStatus.OPEN
    ).first()
    
    if same_side_trade:
        entry_time = same_side_trade.entry_time
        if entry_time.tzinfo: entry_time = entry_time.replace(tzinfo=None)
        duration_mins = (now_time - entry_time).total_seconds() / 60.0
        return SignalResponse(
            signal_id=same_side_trade.signal_id,
            action=None,
            probability=0.0,
            lot_size=0.0,
            allowed=False,
            reason=f"{action} trade already open ({duration_mins:.0f}m)",
            trade_params=None
        )
    
    # Create pending trade record
    trade = Trade(
        id=str(uuid.uuid4()),
        signal_id=signal_id,
        pair=req.pair,
        side=action,
        lot_size=LOT_SIZE,
        status=TradeStatus.PENDING
    )
    db.add(trade)
    db.commit()
    
    return SignalResponse(
        signal_id=signal_id,
        action=action,
        probability=probability,
        lot_size=LOT_SIZE,
        allowed=True,
        reason=None,
        trade_params=trade_params
    )


@router.post("/trade/open", response_model=TradeOpenResponse)
def open_trade(req: TradeOpenRequest, db: Session = Depends(get_db_session)):
    """
    Client notifies that a trade was opened.
    """
    trade = db.query(Trade).filter(Trade.signal_id == req.signal_id).first()
    if not trade:
        raise HTTPException(status_code=404, detail="Signal not found")
    
    trade.entry_price = req.entry_price
    # Use Client Time if provided
    entry_time = req.open_time or datetime.utcnow()
    if entry_time.tzinfo: entry_time = entry_time.replace(tzinfo=None)
    
    trade.entry_time = entry_time
    trade.lot_size = req.lot_size
    trade.status = TradeStatus.OPEN
    db.commit()
    
    return TradeOpenResponse(trade_id=trade.id, status="OPEN")


@router.post("/trade/close", response_model=TradeCloseResponse)
def close_trade(req: TradeCloseRequest, db: Session = Depends(get_db_session)):
    """
    Client notifies that a trade was closed.
    """
    trade = None
    if req.trade_id:
        trade = db.query(Trade).filter(Trade.id == req.trade_id).first()
    elif req.signal_id:
        trade = db.query(Trade).filter(Trade.signal_id == req.signal_id).first()
        
    if not trade:
        raise HTTPException(status_code=404, detail="Trade not found")
    
    trade.exit_price = req.exit_price
    exit_time = req.close_time or datetime.utcnow()
    if exit_time.tzinfo: exit_time = exit_time.replace(tzinfo=None)
    
    trade.exit_time = exit_time
    trade.pnl_usd = req.pnl_usd
    trade.status = TradeStatus.CLOSED
    trade.updated_at = exit_time
    db.commit()
    
    # Update daily risk snapshot
    risk_monitor.update_daily_pnl(db, req.pnl_usd)
    
    return TradeCloseResponse(trade_id=trade.id, status="CLOSED", pnl_usd=req.pnl_usd)


@router.get("/trade/{trade_id}", response_model=TradeResponse)
def get_trade(trade_id: str, db: Session = Depends(get_db_session)):
    """
    Get state of a specific trade.
    """
    trade = db.query(Trade).filter(Trade.id == trade_id).first()
    if not trade:
        raise HTTPException(status_code=404, detail="Trade not found")
    
    return TradeResponse(
        id=trade.id,
        pair=trade.pair,
        side=trade.side,
        lot_size=trade.lot_size,
        status=trade.status.value,
        entry_time=trade.entry_time,
        entry_price=trade.entry_price,
        exit_time=trade.exit_time,
        exit_price=trade.exit_price,
        pnl_usd=trade.pnl_usd
    )


@router.get("/trades/open", response_model=list[TradeResponse])
def get_open_trades(db: Session = Depends(get_db_session)):
    """
    List all currently open trades.
    """
    trades = db.query(Trade).filter(Trade.status == TradeStatus.OPEN).all()
    return [
        TradeResponse(
            id=t.id,
            pair=t.pair,
            side=t.side,
            lot_size=t.lot_size,
            status=t.status.value,
            entry_time=t.entry_time,
            entry_price=t.entry_price,
            exit_time=t.exit_time,
            exit_price=t.exit_price,
            pnl_usd=t.pnl_usd
        ) for t in trades
    ]


@router.get("/status", response_model=RiskStatusResponse)
def get_status(db: Session = Depends(get_db_session)):
    """
    Get current daily PnL, drawdown, and FTMO limit proximity.
    """
    status = risk_monitor.get_risk_status(db)
    return RiskStatusResponse(**status)
