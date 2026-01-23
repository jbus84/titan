"""
FTMO Risk Monitoring Logic for TMS.
"""
from datetime import date
from sqlalchemy.orm import Session

from .models import DailyRiskSnapshot

# FTMO Limits
MAX_DAILY_LOSS_USD = 500.0
MAX_TOTAL_LOSS_USD = 1000.0

# Safety Buffers (stop trading before hard limit)
DAILY_LOSS_BUFFER = 50.0  # Stop at $450 loss
TOTAL_LOSS_BUFFER = 100.0  # Stop at $900 loss


def get_or_create_daily_snapshot(db: Session, initial_equity: float = 10000.0) -> DailyRiskSnapshot:
    """
    Get today's risk snapshot, or create one if it doesn't exist.
    """
    today = date.today().isoformat()
    snapshot = db.query(DailyRiskSnapshot).filter(DailyRiskSnapshot.date == today).first()
    
    if not snapshot:
        snapshot = DailyRiskSnapshot(
            date=today,
            start_equity=initial_equity,
            current_equity=initial_equity,
            daily_pnl=0.0,
            max_daily_drawdown=0.0,
            trade_count=0
        )
        db.add(snapshot)
        db.commit()
        db.refresh(snapshot)
    
    return snapshot


def update_daily_pnl(db: Session, pnl_usd: float) -> DailyRiskSnapshot:
    """
    Update daily PnL after a trade closes.
    """
    snapshot = get_or_create_daily_snapshot(db)
    snapshot.daily_pnl += pnl_usd
    snapshot.current_equity += pnl_usd
    snapshot.trade_count += 1
    
    # Track max drawdown (worst daily loss)
    if snapshot.daily_pnl < 0 and abs(snapshot.daily_pnl) > snapshot.max_daily_drawdown:
        snapshot.max_daily_drawdown = abs(snapshot.daily_pnl)
    
    db.commit()
    db.refresh(snapshot)
    return snapshot


def check_daily_limit(db: Session) -> tuple[bool, str]:
    """
    Check if daily loss limit is approaching.
    Returns (allowed, reason).
    """
    snapshot = get_or_create_daily_snapshot(db)
    threshold = -(MAX_DAILY_LOSS_USD - DAILY_LOSS_BUFFER)  # -$450
    
    if snapshot.daily_pnl <= threshold:
        return False, f"Daily loss limit approaching: ${abs(snapshot.daily_pnl):.2f} (Limit: $500)"
    
    return True, None


def check_total_limit(db: Session, initial_balance: float = 10000.0) -> tuple[bool, str]:
    """
    Check if total loss limit is approaching.
    Returns (allowed, reason).
    """
    snapshot = get_or_create_daily_snapshot(db)
    total_loss = initial_balance - snapshot.current_equity
    threshold = MAX_TOTAL_LOSS_USD - TOTAL_LOSS_BUFFER  # $900
    
    if total_loss >= threshold:
        return False, f"Total loss limit approaching: ${total_loss:.2f} (Limit: $1000)"
    
    return True, None


def can_trade(db: Session) -> tuple[bool, str | None]:
    """
    Combined check: can we open a new trade?
    NOTE: Daily limit disabled during backtesting as all sim dates count as 'today'.
    """
    # DISABLED FOR BACKTEST - Re-enable for live trading
    # daily_ok, daily_reason = check_daily_limit(db)
    # if not daily_ok:
    #     return False, daily_reason
    
    total_ok, total_reason = check_total_limit(db)
    if not total_ok:
        return False, total_reason
    
    return True, None


def get_risk_status(db: Session, initial_balance: float = 10000.0) -> dict:
    """
    Get current risk status summary.
    """
    snapshot = get_or_create_daily_snapshot(db)
    total_pnl = snapshot.current_equity - initial_balance
    
    return {
        "date": snapshot.date,
        "start_equity": snapshot.start_equity,
        "current_equity": snapshot.current_equity,
        "daily_pnl": snapshot.daily_pnl,
        "total_pnl": total_pnl,
        "max_daily_drawdown": snapshot.max_daily_drawdown,
        "trade_count": snapshot.trade_count,
        "daily_limit_remaining": MAX_DAILY_LOSS_USD + snapshot.daily_pnl,
        "total_limit_remaining": MAX_TOTAL_LOSS_USD + total_pnl,
        "can_trade": can_trade(db)[0]
    }
