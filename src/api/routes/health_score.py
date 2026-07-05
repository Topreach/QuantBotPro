"""
Portfolio Health Score Routes
=============================
REST API endpoints for the Portfolio Health Score.
Provides composite health assessment with dimension breakdowns.
"""

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Query, Request

from api.models.health_score import (
    HealthDimensionResponse,
    HealthScoreStatusResponse,
    PortfolioHealthResponse,
)
from api.services.health_score_service import (
    compute_health_score,
    get_health_score_status,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_engine_components(request: Request) -> Dict[str, Any]:
    """Extract engine components from app state."""
    app = request.app
    return {
        "allocator": getattr(app.state, "allocator", None),
        "position_manager": getattr(app.state, "position_manager", None),
        "risk_engine": getattr(app.state, "risk_engine", None),
    }


@router.get("", response_model=PortfolioHealthResponse)
async def portfolio_health(request: Request):
    """
    Get comprehensive portfolio health score.

    Returns a composite score (0-100) with breakdowns across:
    - Profitability
    - Risk Control
    - Diversification
    - Drawdown Control
    - Consistency

    Also includes top concerns and actionable recommendations.
    """
    components = _get_engine_components(request)

    # Extract data from app state
    portfolio_value = 0.0
    positions: List[Dict[str, Any]] = []
    risk_metrics: Dict[str, Any] = {}

    if components["allocator"]:
        try:
            portfolio_value = components["allocator"].get_total_equity() or 0.0
        except Exception:
            pass

    if components["position_manager"]:
        try:
            positions = components["position_manager"].get_positions() or []
        except Exception:
            pass

    if components["risk_engine"]:
        try:
            metrics = components["risk_engine"].compute_risk_metrics()
            if metrics:
                risk_metrics = {
                    "var_95": getattr(metrics, "var_95", None),
                    "max_drawdown": getattr(metrics, "max_drawdown", None),
                    "volatility": getattr(metrics, "volatility", None),
                    "sharpe_ratio": getattr(metrics, "sharpe_ratio", None),
                    "leverage": getattr(metrics, "leverage", 0),
                }
        except Exception:
            pass

    result = compute_health_score(
        portfolio_value=portfolio_value,
        positions=positions,
        risk_metrics=risk_metrics,
    )

    return PortfolioHealthResponse(
        composite_score=result.composite_score,
        dimensions=[
            HealthDimensionResponse(
                name=d.name,
                score=d.score,
                weight=d.weight,
                details=d.details,
                warnings=d.warnings,
            )
            for d in result.dimensions
        ],
        rating=result.rating,
        top_concerns=result.top_concerns,
        recommendations=result.recommendations,
        timestamp=result.timestamp,
    )


@router.get("/status", response_model=HealthScoreStatusResponse)
async def health_score_status(request: Request):
    """Get the status of the Portfolio Health Score engine."""
    status = get_health_score_status()
    return HealthScoreStatusResponse(**status)
