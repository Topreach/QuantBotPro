"""
Trade Journal Models
====================
Pydantic models for the Trade Journal API.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class TradeEntryResponse(BaseModel):
    """A single trade entry in the journal."""

    symbol: str
    side: str
    entry_price: float
    exit_price: Optional[float] = None
    quantity: float = 0.0
    entry_time: datetime
    exit_time: Optional[datetime] = None
    pnl: Optional[float] = None
    pnl_pct: Optional[float] = None
    entry_reason: str = ""
    exit_reason: str = ""
    strategy: str = ""
    regime_at_entry: str = ""
    tags: List[str] = Field(default_factory=list)
    mistakes: List[str] = Field(default_factory=list)
    lessons: List[str] = Field(default_factory=list)
    rating: Optional[str] = None


class JournalSummaryResponse(BaseModel):
    """Summary statistics from the trade journal."""

    total_trades: int
    open_trades: int
    closed_trades: int
    win_rate: float
    total_pnl: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    avg_holding_period: float
    best_trade: Optional[Dict[str, Any]] = None
    worst_trade: Optional[Dict[str, Any]] = None
    recent_mistakes: List[str] = Field(default_factory=list)
    strategy_performance: Dict[str, Any] = Field(default_factory=dict)


class TradeEntryRequest(BaseModel):
    """Request to record a trade entry."""

    symbol: str = Field(..., min_length=1)
    side: str = Field(..., pattern="^(long|short)$")
    price: float = Field(..., gt=0)
    quantity: float = Field(..., ge=0)
    reason: str = ""
    strategy: str = ""
    regime: str = ""
    tags: List[str] = Field(default_factory=list)


class TradeExitRequest(BaseModel):
    """Request to record a trade exit."""

    symbol: str = Field(..., min_length=1)
    price: float = Field(..., gt=0)
    reason: str = ""


class JournalStatusResponse(BaseModel):
    """Trade journal status."""

    total_trades: int
    open_trades: int
    closed_trades: int
    win_rate: float
    total_pnl: float
