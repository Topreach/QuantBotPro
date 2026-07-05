"""
Position Models
===============
Pydantic models for position-related endpoints.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class PositionItem(BaseModel):
    """A single position."""
    strategy: str = Field(..., description="Strategy name")
    symbol: str = Field(..., description="Trading symbol")
    direction: float = Field(..., description="Position direction (-1 short, 1 long)")
    quantity: float = Field(..., description="Position quantity")
    entry_price: float = Field(..., description="Entry price")
    entry_time: int = Field(..., description="Entry timestamp (ms)")
    current_price: Optional[float] = Field(None, description="Current market price")
    unrealized_pnl: float = Field(..., description="Unrealized P&L")
    realized_pnl: float = Field(..., description="Realized P&L")
    total_pnl: float = Field(..., description="Total P&L")
    return_pct: float = Field(..., description="Return as percentage")
    holding_time_hours: float = Field(..., description="Holding time in hours")
    fees_paid: float = Field(..., description="Fees paid")
    status: str = Field(..., description="Position status (OPEN/CLOSED)")
    exit_price: Optional[float] = Field(None, description="Exit price (if closed)")
    exit_time: Optional[int] = Field(None, description="Exit timestamp (if closed)")
    leverage: Optional[float] = Field(None, description="Position leverage (e.g., 1.0, 2.5, 3.0)")


class OpenPositionsResponse(BaseModel):
    """List of open positions."""
    positions: List[PositionItem] = Field(..., description="Open positions")
    total_count: int = Field(..., description="Total number of open positions")
    total_unrealized_pnl: float = Field(..., description="Sum of unrealized P&L")
    total_exposure: float = Field(..., description="Total position exposure")


class ClosedPositionsResponse(BaseModel):
    """List of closed positions."""
    positions: List[PositionItem] = Field(..., description="Closed positions")
    total_count: int = Field(..., description="Total number of closed positions")
    total_realized_pnl: float = Field(..., description="Sum of realized P&L")


class PositionSummaryResponse(BaseModel):
    """Position summary."""
    n_open: int = Field(..., description="Number of open positions")
    n_closed: int = Field(..., description="Number of closed positions")
    total_exposure: float = Field(..., description="Total exposure")
    total_unrealized_pnl: float = Field(..., description="Total unrealized P&L")
    total_realized_pnl: float = Field(..., description="Total realized P&L")
    total_pnl: float = Field(..., description="Total P&L")
    win_rate: float = Field(0.0, description="Win rate percentage")
    avg_holding_hours: float = Field(0.0, description="Average holding time in hours")
    avg_win: float = Field(0.0, description="Average winning trade P&L")
    avg_loss: float = Field(0.0, description="Average losing trade P&L")
    profit_factor: float = Field(0.0, description="Profit factor (gross win / gross loss)")
    max_drawdown: float = Field(0.0, description="Maximum drawdown from closed positions")
    largest_winner: float = Field(0.0, description="Largest winning trade P&L")
    largest_loser: float = Field(0.0, description="Largest losing trade P&L")
    open_positions: List[PositionItem] = Field(..., description="Open positions")
    recent_closed: List[PositionItem] = Field(..., description="Recently closed positions")


class PositionStatsResponse(BaseModel):
    """Detailed position statistics."""
    total_trades: int = Field(..., description="Total number of trades")
    win_rate: float = Field(..., description="Win rate percentage")
    avg_holding_hours: float = Field(..., description="Average holding time in hours")
    avg_win: float = Field(..., description="Average winning trade P&L")
    avg_loss: float = Field(..., description="Average losing trade P&L")
    profit_factor: float = Field(..., description="Profit factor")
    max_drawdown: float = Field(..., description="Maximum drawdown")
    largest_winner: float = Field(..., description="Largest winning trade P&L")
    largest_loser: float = Field(..., description="Largest losing trade P&L")
    total_pnl: float = Field(..., description="Total P&L")
    total_realized_pnl: float = Field(..., description="Total realized P&L")
    total_unrealized_pnl: float = Field(..., description="Total unrealized P&L")
