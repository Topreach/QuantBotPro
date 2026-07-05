"""
Risk Routes
===========
Risk check, limit configuration, breach history, and analytics endpoints.
"""

import logging
from typing import Any, Dict, Optional

from fastapi import APIRouter, Body, Depends, Request

from api.models.risk import (
    RiskAnalyticsResponse,
    RiskCheckResponse,
    RiskLimitItem,
    RiskLimitsResponse,
    RiskStatusResponse,
    UpdateRiskLimitRequest,
)
from api.services.risk_service import (
    get_risk_analytics,
    get_risk_limits,
    get_risk_status,
    run_risk_check,
    update_risk_limit,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_risk_governor(request: Request) -> Any:
    """Extract risk governor from app state."""
    return getattr(request.app.state, "risk_governor", None)


@router.get("/check", response_model=RiskCheckResponse)
async def risk_check(request: Request):
    """
    Run all risk checks and return results.

    Uses current equity and exposure from the system state.
    """
    rg = _get_risk_governor(request)
    current_equity = getattr(request.app.state, "current_equity", 10000.0)
    current_exposure = getattr(request.app.state, "current_exposure", 0.0)
    position_manager = getattr(request.app.state, "position_manager", None)
    positions = None
    if position_manager:
        try:
            positions = position_manager.get_open_positions()
        except Exception:
            pass

    return run_risk_check(rg, current_equity, current_exposure, positions)


@router.get("/limits", response_model=RiskLimitsResponse)
async def risk_limits(request: Request):
    """
    Get current risk limit configurations.
    """
    rg = _get_risk_governor(request)
    return get_risk_limits(rg)


@router.put("/limits", response_model=RiskLimitItem)
async def update_limit(
    request: Request,
    update: UpdateRiskLimitRequest,
):
    """
    Update a specific risk limit value.

    Requires authorized_by field for audit trail.
    """
    rg = _get_risk_governor(request)
    return update_risk_limit(rg, update.limit_name, update.new_value)


@router.get("/status", response_model=RiskStatusResponse)
async def risk_status(request: Request):
    """
    Get risk governor status including halt state, breach history, and analytics.
    """
    rg = _get_risk_governor(request)
    return get_risk_status(rg)


@router.get("/analytics", response_model=RiskAnalyticsResponse)
async def risk_analytics(request: Request):
    """
    Get comprehensive risk analytics.

    Returns VaR (95%/99%), CVaR (95%/99%), Sharpe ratio, Sortino ratio,
    current drawdown, and return distribution statistics.
    """
    rg = _get_risk_governor(request)
    return get_risk_analytics(rg)
