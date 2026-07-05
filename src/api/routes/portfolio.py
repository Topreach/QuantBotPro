"""
Portfolio Routes
================
Portfolio overview, allocation breakdown, and history endpoints.
"""

import logging
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, Query, Request

from api.models.portfolio import (
    AllocationResponse,
    PortfolioHistoryResponse,
    PortfolioSummary,
)
from api.services.portfolio_service import (
    get_allocation_report,
    get_portfolio_history,
    get_portfolio_holdings,
    get_portfolio_summary,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_engine_components(request: Request) -> Dict[str, Any]:
    """Extract engine components from app state."""
    app = request.app
    return {
        "allocator": getattr(app.state, "allocator", None),
        "position_manager": getattr(app.state, "position_manager", None),
        "initial_capital": getattr(app.state, "initial_capital", 10000.0),
    }


@router.get("", response_model=PortfolioSummary)
async def portfolio_summary(request: Request):
    """
    Get overall portfolio summary including equity, exposure, and P&L.
    """
    components = _get_engine_components(request)
    return get_portfolio_summary(
        allocator=components["allocator"],
        position_manager=components["position_manager"],
        initial_capital=components["initial_capital"],
    )


@router.get("/holdings")
async def portfolio_holdings(request: Request):
    """
    Get current portfolio holdings with P&L breakdown.
    """
    components = _get_engine_components(request)
    return get_portfolio_holdings(
        allocator=components["allocator"],
        position_manager=components["position_manager"],
        initial_capital=components["initial_capital"],
    )


@router.get("/allocation", response_model=AllocationResponse)
async def allocation_breakdown(request: Request):
    """
    Get current allocation breakdown per strategy.
    """
    components = _get_engine_components(request)
    return get_allocation_report(allocator=components["allocator"])


@router.get("/history", response_model=PortfolioHistoryResponse)
async def portfolio_history(
    request: Request,
    period: str = Query("1m", description="History period (7d, 1m, 3m, 1y, all)"),
    limit: int = Query(100, description="Maximum number of history points"),
):
    """
    Get portfolio equity history over time.
    """
    components = _get_engine_components(request)
    return get_portfolio_history(
        position_manager=components["position_manager"],
        initial_capital=components["initial_capital"],
        limit=limit,
    )
