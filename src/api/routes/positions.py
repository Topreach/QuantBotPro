"""
Position Routes
===============
Open/closed position listing, individual position lookup, and summary.
"""

import logging
from typing import Any, Dict

from fastapi import APIRouter, Depends, Path, Query, Request

from api.models.positions import (
    ClosedPositionsResponse,
    OpenPositionsResponse,
    PositionItem,
    PositionStatsResponse,
    PositionSummaryResponse,
)
from api.services.position_service import (
    get_closed_positions,
    get_open_positions,
    get_position_by_strategy,
    get_position_stats,
    get_position_summary,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_position_manager(request: Request) -> Any:
    """Extract position manager from app state."""
    return getattr(request.app.state, "position_manager", None)


@router.get("", response_model=OpenPositionsResponse)
async def list_open_positions(request: Request):
    """
    Get all currently open positions.
    """
    pm = _get_position_manager(request)
    return get_open_positions(pm)


@router.get("/closed", response_model=ClosedPositionsResponse)
async def list_closed_positions(
    request: Request,
    limit: int = Query(100, description="Maximum number of closed positions"),
):
    """
    Get recently closed positions.
    """
    pm = _get_position_manager(request)
    return get_closed_positions(pm, limit=limit)


@router.get("/summary", response_model=PositionSummaryResponse)
async def position_summary(request: Request):
    """
    Get position summary with counts and aggregated P&L.
    """
    pm = _get_position_manager(request)
    return get_position_summary(pm)


@router.get("/stats", response_model=PositionStatsResponse)
async def position_stats(request: Request):
    """
    Get detailed position statistics including win rate, drawdown, profit factor.
    """
    pm = _get_position_manager(request)
    return get_position_stats(pm)


@router.get("/{strategy}", response_model=PositionItem)
async def get_position(
    request: Request,
    strategy: str = Path(..., description="Strategy name"),
):
    """
    Get position for a specific strategy.
    """
    pm = _get_position_manager(request)
    return get_position_by_strategy(pm, strategy)
