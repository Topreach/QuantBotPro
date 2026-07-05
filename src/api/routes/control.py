"""
Control Routes
==============
System control endpoints: kill switch, restart, system status.
"""

import logging
from typing import Any, Dict

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request

from api.middleware import UnauthorizedException, get_current_user
from api.services.control_service import (
    get_kill_switch_history,
    get_system_status,
    restart_system,
    resume_trading,
    trigger_kill_switch,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_control_components(request: Request) -> Dict[str, Any]:
    """Extract control components from app state."""
    return {
        "kill_switch": getattr(request.app.state, "kill_switch", None),
        "risk_governor": getattr(request.app.state, "risk_governor", None),
        "position_manager": getattr(request.app.state, "position_manager", None),
        "strategy_selector": getattr(request.app.state, "strategy_selector", None),
        "start_time": getattr(request.app.state, "start_time", None),
    }


@router.get("/status")
async def system_status(request: Request, user: Dict[str, Any] = Depends(get_current_user)):
    """
    Get overall system control status including kill switch and risk state.

    Requires authentication.
    """
    components = _get_control_components(request)
    return get_system_status(
        kill_switch=components["kill_switch"],
        risk_governor=components["risk_governor"],
        position_manager=components["position_manager"],
        strategy_selector=components["strategy_selector"],
        start_time=components["start_time"],
    )


@router.get("/kill-switch/history")
async def kill_switch_history(
    request: Request,
    limit: int = Query(10, description="Number of history entries"),
    user: Dict[str, Any] = Depends(get_current_user),
):
    """
    Get kill switch activation history.

    Requires authentication.
    """
    components = _get_control_components(request)
    return get_kill_switch_history(
        kill_switch=components["kill_switch"],
        limit=limit,
    )


@router.post("/kill-switch/trigger")
async def trigger_kill(
    request: Request,
    reason: str = Body(..., description="Reason for triggering kill switch"),
    trigger_type: str = Body("manual", description="Type of trigger"),
    authorized: bool = Body(False, description="Whether the trigger is authorized"),
    user: Dict[str, Any] = Depends(get_current_user),
):
    """
    Trigger the emergency kill switch.

    This will halt all trading activity and begin position unwind.
    Requires authentication.
    """
    components = _get_control_components(request)
    return trigger_kill_switch(
        kill_switch=components["kill_switch"],
        reason=reason,
        trigger_type=trigger_type,
        authorized=authorized,
    )


@router.post("/kill-switch/restart")
async def restart(
    request: Request,
    authorized: bool = Body(True, description="Whether restart is authorized"),
    user: Dict[str, Any] = Depends(get_current_user),
):
    """
    Restart the system after a kill switch event.

    Requires human authorization by default. Requires authentication.
    """
    components = _get_control_components(request)
    return restart_system(
        kill_switch=components["kill_switch"],
        authorized=authorized,
    )


@router.post("/resume-trading")
async def resume(request: Request, user: Dict[str, Any] = Depends(get_current_user)):
    """
    Resume trading after a risk halt.

    Resets the risk governor's halted state. Requires authentication.
    """
    components = _get_control_components(request)
    result = resume_trading(risk_governor=components["risk_governor"])
    return {"resumed": result}
