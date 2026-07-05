"""
Alert Routes
============
Alert listing and summary endpoints.
"""

import logging
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from api.middleware import UnauthorizedException, get_current_user
from api.models.alerts import AlertItem, AlertSummaryResponse, AlertsResponse
from api.services.alert_service import (
    get_alert_summary,
    get_alerts_by_source,
    get_recent_alerts,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_alert_manager(request: Request) -> Any:
    """Extract alert manager from app state."""
    return getattr(request.app.state, "alert_manager", None)


@router.get("", response_model=AlertsResponse)
async def list_alerts(
    request: Request,
    limit: int = Query(50, description="Maximum number of alerts"),
    severity: Optional[str] = Query(None, description="Filter by severity"),
    user: Dict[str, Any] = Depends(get_current_user),
):
    """
    Get recent alerts, optionally filtered by severity.

    Requires authentication.
    """
    am = _get_alert_manager(request)
    return get_recent_alerts(am, limit=limit, severity=severity)


@router.get("/by-source", response_model=AlertsResponse)
async def alerts_by_source(
    request: Request,
    source: str = Query(..., description="Source name to filter by"),
    limit: int = Query(20, description="Maximum number of alerts"),
    user: Dict[str, Any] = Depends(get_current_user),
):
    """
    Get alerts from a specific source.

    Requires authentication.
    """
    am = _get_alert_manager(request)
    return get_alerts_by_source(am, source=source, limit=limit)


@router.get("/summary", response_model=AlertSummaryResponse)
async def alert_summary(request: Request, user: Dict[str, Any] = Depends(get_current_user)):
    """
    Get alert summary statistics.

    Requires authentication.
    """
    am = _get_alert_manager(request)
    return get_alert_summary(am)


@router.post("/create", response_model=dict)
async def create_alert(request: Request, user: Dict[str, Any] = Depends(get_current_user)):
    """
    Create a new alert.

    Requires authentication.
    """
    body = await request.json()
    title = body.get("title", "").strip()
    message = body.get("message", "").strip()
    severity = body.get("severity", "info")
    source = body.get("source", "system")
    component = body.get("component", "")

    if not title:
        raise HTTPException(status_code=400, detail="Alert title is required")

    am = _get_alert_manager(request)
    if am and hasattr(am, "emit_alert"):
        import time
        alert = {
            "alert_id": f"alert_{int(time.time() * 1000)}",
            "title": title,
            "message": message,
            "severity": severity,
            "source": source,
            "component": component or source,
            "details": {},
            "timestamp": int(time.time() * 1000),
        }
        am.emit_alert(alert)
        return {"alert": alert, "message": "Alert created"}
    else:
        # Fallback: return the alert without persisting
        import time
        return {
            "alert": {
                "alert_id": f"alert_{int(time.time() * 1000)}",
                "title": title,
                "message": message,
                "severity": severity,
                "source": source,
                "component": component or source,
                "details": {},
                "timestamp": int(time.time() * 1000),
            },
            "message": "Alert created (no alert manager)",
        }
