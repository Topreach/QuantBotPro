"""
Economic Calendar Routes
========================
REST API endpoints for the Economic Calendar.
Provides upcoming events, risk assessments, and event dashboard.
"""

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Query, Request

from api.models.calendar import (
    CalendarStatusResponse,
    EconomicEventResponse,
    EventDashboardResponse,
    EventRiskAssessmentResponse,
)
from api.services.calendar_service import (
    get_calendar_status,
    get_event_dashboard,
    get_upcoming_events,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_engine_components(request: Request) -> Dict[str, Any]:
    """Extract engine components from app state."""
    app = request.app
    return {
        "allocator": getattr(app.state, "allocator", None),
        "position_manager": getattr(app.state, "position_manager", None),
    }


@router.get("/upcoming", response_model=list[EconomicEventResponse])
async def calendar_upcoming(
    request: Request,
    days: int = Query(7, ge=1, le=90, description="Lookahead days"),
    min_importance: str = Query(
        "low", description="Minimum importance (low, medium, high, critical)"
    ),
    category: Optional[str] = Query(
        None, description="Filter by category"
    ),
):
    """
    Get upcoming economic events.

    Supports filtering by importance level and category.
    Results sorted by event time ascending.
    """
    events = get_upcoming_events(
        days=days,
        min_importance=min_importance,
        category=category,
    )
    return [EconomicEventResponse(**e) for e in events]


@router.get("/dashboard", response_model=EventDashboardResponse)
async def calendar_dashboard(
    request: Request,
    days: int = Query(14, ge=1, le=90, description="Lookahead days"),
):
    """
    Get complete event risk dashboard.

    Returns all upcoming events with risk assessments,
    portfolio exposure analysis, and recommended actions.
    """
    components = _get_engine_components(request)

    portfolio_value = 0.0
    positions: List[Dict[str, Any]] = []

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

    dashboard = get_event_dashboard(
        days=days,
        portfolio_value=portfolio_value,
        positions=positions,
    )

    return EventDashboardResponse(
        total_upcoming_events=dashboard["total_upcoming_events"],
        critical_events=dashboard["critical_events"],
        high_risk_events=dashboard["high_risk_events"],
        moderate_risk_events=dashboard["moderate_risk_events"],
        total_exposure_at_risk=dashboard["total_exposure_at_risk"],
        assessments=[
            EventRiskAssessmentResponse(**a)
            for a in dashboard["assessments"]
        ],
    )


@router.get("/status", response_model=CalendarStatusResponse)
async def calendar_status(request: Request):
    """Get the status of the Economic Calendar."""
    status = get_calendar_status()
    return CalendarStatusResponse(**status)
