"""
Portfolio Models
================
Pydantic models for portfolio-related endpoints.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class PortfolioSummary(BaseModel):
    """Overall portfolio summary."""
    total_equity: float = Field(..., description="Current total portfolio equity")
    initial_capital: float = Field(..., description="Initial capital")
    total_exposure: float = Field(..., description="Total absolute exposure")
    net_exposure: float = Field(..., description="Net exposure (long - short)")
    exposure_ratio: float = Field(..., description="Exposure as fraction of capital")
    buying_power: float = Field(0.0, description="Available buying power")
    total_unrealized_pnl: float = Field(..., description="Total unrealized P&L")
    total_realized_pnl: float = Field(..., description="Total realized P&L")
    total_pnl: float = Field(..., description="Total P&L (realized + unrealized)")
    total_return_pct: float = Field(..., description="Total return as percentage")
    day_change_pct: float = Field(0.0, description="Daily change percentage")
    n_open_positions: int = Field(..., description="Number of open positions")
    n_closed_positions: int = Field(..., description="Number of closed positions")
    n_assets: int = Field(0, description="Number of unique assets held")
    n_strategies: int = Field(0, description="Number of active strategies")
    diversification_score: float = Field(0.5, description="Diversification score [0, 1]")
    top_asset_concentration: float = Field(0.0, description="Top asset concentration [0, 1]")
    rebalancing_suggestions: list = Field([], description="List of rebalancing suggestions")


class PortfolioHistoryPoint(BaseModel):
    """A single portfolio history data point."""
    timestamp: int = Field(..., description="Unix timestamp in milliseconds")
    equity: float = Field(..., description="Portfolio equity at this point")
    exposure: float = Field(..., description="Total exposure at this point")
    pnl: float = Field(..., description="Cumulative P&L at this point")


class PortfolioHistoryResponse(BaseModel):
    """Portfolio history response."""
    points: List[PortfolioHistoryPoint] = Field(..., description="Historical data points")
    interval: str = Field("1h", description="Interval between data points")


class AllocationItem(BaseModel):
    """A single allocation item."""
    strategy: str = Field(..., description="Strategy name")
    symbol: str = Field("", description="Trading symbol")
    direction: float = Field(..., description="Position direction (-1, 0, 1)")
    size_usdt: float = Field(..., description="Position size in USDT")
    size_abs: float = Field(..., description="Absolute position size")
    confidence: float = Field(..., description="Signal confidence [0, 1]")
    weight: float = Field(..., description="Strategy allocation weight")
    expected_return: Optional[float] = Field(None, description="Expected return")
    expected_risk: Optional[float] = Field(None, description="Expected risk")


class AllocationResponse(BaseModel):
    """Current allocation breakdown."""
    capital: float = Field(..., description="Current capital")
    total_exposure: float = Field(..., description="Total absolute exposure")
    net_exposure: float = Field(..., description="Net exposure")
    exposure_ratio: float = Field(..., description="Exposure ratio")
    n_active_positions: int = Field(..., description="Number of active positions")
    allocations: Dict[str, AllocationItem] = Field(..., description="Per-strategy allocations")
