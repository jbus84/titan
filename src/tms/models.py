"""
SQLAlchemy models for Trade Management Service.
"""
from datetime import datetime
from enum import Enum
from sqlalchemy import Column, Integer, String, Float, DateTime, Enum as SQLEnum, ForeignKey
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class TradeStatus(str, Enum):
    PENDING = "PENDING"
    OPEN = "OPEN"
    CLOSED = "CLOSED"
    CANCELLED = "CANCELLED"


class Trade(Base):
    """
    Represents a single trade in the system.
    """
    __tablename__ = "trades"

    id = Column(String, primary_key=True)
    signal_id = Column(String, nullable=False, index=True)
    pair = Column(String(10), nullable=False)
    side = Column(String(4), nullable=False)  # BUY or SELL
    lot_size = Column(Float, nullable=False)
    
    entry_time = Column(DateTime, nullable=True)
    entry_price = Column(Float, nullable=True)
    
    exit_time = Column(DateTime, nullable=True)
    exit_price = Column(Float, nullable=True)
    
    status = Column(SQLEnum(TradeStatus), default=TradeStatus.PENDING, nullable=False)
    
    pnl_bps = Column(Float, nullable=True)
    pnl_usd = Column(Float, nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    def __repr__(self):
        return f"<Trade {self.id} {self.pair} {self.side} {self.status}>"


class DailyRiskSnapshot(Base):
    """
    Tracks daily risk metrics for FTMO compliance.
    """
    __tablename__ = "daily_risk_snapshots"

    date = Column(String(10), primary_key=True)  # YYYY-MM-DD
    start_equity = Column(Float, nullable=False, default=10000.0)
    current_equity = Column(Float, nullable=False, default=10000.0)
    daily_pnl = Column(Float, nullable=False, default=0.0)
    max_daily_drawdown = Column(Float, nullable=False, default=0.0)
    trade_count = Column(Integer, nullable=False, default=0)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    def __repr__(self):
        return f"<DailyRiskSnapshot {self.date} PnL={self.daily_pnl:.2f}>"
