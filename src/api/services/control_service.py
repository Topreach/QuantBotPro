"""
Control Service
===============
Wraps KillSwitch and system control operations for API consumption.
"""

import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from api.middleware import KillSwitchActiveException

logger = logging.getLogger(__name__)


def _format_uptime(seconds: Optional[float]) -> str:
    """Format uptime seconds into a human-readable string."""
    if seconds is None:
        return "0s"
    days, remainder = divmod(int(seconds), 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, secs = divmod(remainder, 60)
    parts = []
    if days > 0:
        parts.append(f"{days}d")
    if hours > 0:
        parts.append(f"{hours}h")
    if minutes > 0:
        parts.append(f"{minutes}m")
    parts.append(f"{secs}s")
    return " ".join(parts)


def _get_kill_switch_state(ks_status: Dict[str, Any]) -> str:
    """Get the kill switch state string."""
    return ks_status.get("state", "armed")


def _is_kill_switch_active(ks_status: Dict[str, Any]) -> bool:
    """Determine if kill switch is in an active (non-armed) state."""
    state = _get_kill_switch_state(ks_status)
    return state in ("triggered", "unwinding", "halted", "recovering")


def get_system_status(
    kill_switch: Any,
    risk_governor: Any,
    position_manager: Optional[Any] = None,
    strategy_selector: Optional[Any] = None,
    start_time: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Get overall system control status with rich details.

    Args:
        kill_switch: KillSwitch instance
        risk_governor: RiskGovernor instance
        position_manager: Optional PositionManager for position counts
        strategy_selector: Optional StrategySelector for active strategies
        start_time: Optional system start timestamp for uptime calculation

    Returns:
        Dict with comprehensive system status matching Flutter model expectations
    """
    ks_status = kill_switch.get_status()
    rg_status = risk_governor.get_status()

    # Compute uptime
    uptime_seconds = None
    if start_time:
        uptime_seconds = time.time() - start_time

    # Count open positions
    n_open_positions = None
    if position_manager and hasattr(position_manager, "get_open_positions"):
        try:
            positions = position_manager.get_open_positions()
            n_open_positions = len(positions) if isinstance(positions, (list, dict)) else 0
        except Exception:
            pass

    # Count active strategies
    n_active_strategies = None
    total_strategies = None
    if strategy_selector and hasattr(strategy_selector, "strategy_names"):
        try:
            names = strategy_selector.strategy_names
            n_active_strategies = len(names)
            total_strategies = len(names)  # all strategies are active by default
        except Exception:
            pass

    # Determine if system is running (not halted by kill switch or risk governor)
    is_halted = kill_switch.is_halted() or rg_status.get("trading_halted", False)
    is_running = not is_halted

    # Get last activation unwind details if available
    last_activation = ks_status.get("last_activation")
    positions_unwound = 0
    total_value_unwound = 0.0
    if last_activation and isinstance(last_activation, dict):
        unwind_result = last_activation.get("unwind_result", {})
        if unwind_result:
            positions_unwound = unwind_result.get("positions_closed", 0)
            total_value_unwound = 0.0  # KillSwitch doesn't track P&L value

    # Get trigger info
    trigger = ks_status.get("trigger")
    trigger_reason = ks_status.get("trigger_reason")
    triggered_at = ks_status.get("triggered_at")

    # Format triggered_at as ISO string if present
    triggered_at_str = None
    if triggered_at:
        triggered_at_str = datetime.fromtimestamp(triggered_at, tz=timezone.utc).isoformat()

    # Get risk governor drawdown info from analytics
    current_drawdown = 0.0
    max_drawdown = risk_governor.max_drawdown if hasattr(risk_governor, 'max_drawdown') else 0.15
    daily_loss = 0.0
    daily_loss_limit = risk_governor.daily_loss_limit if hasattr(risk_governor, 'daily_loss_limit') else 0.05

    # Try to get current drawdown from analytics
    if hasattr(risk_governor, 'get_analytics'):
        try:
            analytics = risk_governor.get_analytics()
            current_drawdown = analytics.get("current_drawdown", 0.0)
        except Exception:
            pass

    return {
        "is_running": is_running,
        "is_halted": is_halted,
        "halt_reason": rg_status.get("halt_reason") or trigger_reason,
        "kill_switch": {
            "active": _is_kill_switch_active(ks_status),
            "state": _get_kill_switch_state(ks_status),
            "trigger": trigger,
            "trigger_reason": trigger_reason,
            "triggered_at": triggered_at_str,
            "triggered_by": trigger,
            "reason": trigger_reason,
            "positions_unwound": positions_unwound,
            "total_value_unwound": total_value_unwound,
            "require_human_restart": ks_status.get("require_human_restart", True),
            "n_activations": ks_status.get("n_activations", 0),
            "last_activation": last_activation,
        },
        "risk_governor": {
            "trading_halted": rg_status.get("trading_halted", False),
            "halt_reason": rg_status.get("halt_reason"),
            "current_drawdown": current_drawdown,
            "max_drawdown": max_drawdown,
            "daily_loss": daily_loss,
            "daily_loss_limit": daily_loss_limit,
            "n_breaches": rg_status.get("n_breaches", 0),
        },
        "active_strategies": n_active_strategies,
        "total_strategies": total_strategies,
        "started_at": datetime.fromtimestamp(start_time, tz=timezone.utc).isoformat() if start_time else None,
        "uptime": _format_uptime(uptime_seconds),
        "uptime_seconds": uptime_seconds,
        "n_open_positions": n_open_positions,
    }


def get_kill_switch_history(
    kill_switch: Any,
    limit: int = 10,
) -> List[Dict[str, Any]]:
    """
    Get kill switch activation history.

    Args:
        kill_switch: KillSwitch instance
        limit: Maximum number of history entries

    Returns:
        List of activation history entries
    """
    if hasattr(kill_switch, "get_activation_history"):
        return kill_switch.get_activation_history(limit=limit)
    return []


def trigger_kill_switch(
    kill_switch: Any,
    reason: str,
    trigger_type: str = "manual",
    authorized: bool = False,
) -> Dict[str, Any]:
    """
    Trigger the kill switch.

    Args:
        kill_switch: KillSwitch instance
        reason: Human-readable reason
        trigger_type: Type of trigger
        authorized: Whether the trigger is authorized

    Returns:
        Dict with trigger result matching Flutter KillSwitchTriggerResponse format
    """
    from governance.kill_switch import KillSwitchTrigger

    trigger_map = {
        "manual": KillSwitchTrigger.MANUAL,
        "max_drawdown": KillSwitchTrigger.MAX_DRAWDOWN,
        "daily_loss": KillSwitchTrigger.DAILY_LOSS,
        "weekly_loss": KillSwitchTrigger.WEEKLY_LOSS,
        "meta_drift": KillSwitchTrigger.META_DRIFT,
        "exchange_error": KillSwitchTrigger.EXCHANGE_ERROR,
        "data_quality": KillSwitchTrigger.DATA_QUALITY,
        "system_error": KillSwitchTrigger.SYSTEM_ERROR,
    }

    ks_trigger = trigger_map.get(trigger_type, KillSwitchTrigger.MANUAL)
    result = kill_switch.trigger(reason, ks_trigger)

    if not result.get("triggered", False):
        raise KillSwitchActiveException(
            f"Kill switch already in state: {result.get('state', 'unknown')}"
        )

    logger.critical(f"Kill switch triggered via API: {reason}")

    # Return in Flutter-compatible format
    return {
        "success": True,
        "message": f"Kill switch triggered: {reason}",
        "positions_unwound": 0,
        "total_value_unwound": 0.0,
    }


def restart_system(
    kill_switch: Any,
    authorized: bool = True,
) -> Dict[str, Any]:
    """
    Restart the system after a kill switch event.

    Args:
        kill_switch: KillSwitch instance
        authorized: Whether restart is authorized

    Returns:
        Dict with restart result matching Flutter RestartResponse format
    """
    result = kill_switch.restart(authorized=authorized)

    if not result.get("restarted", False):
        raise KillSwitchActiveException(result.get("reason", "Restart failed"))

    logger.warning("System restart initiated via API")

    # Generate a restart ID from timestamp
    restart_id = f"restart-{int(time.time())}"

    return {
        "success": True,
        "message": "System restart initiated successfully",
        "restart_id": restart_id,
    }


def resume_trading(risk_governor: Any) -> bool:
    """
    Resume trading after a risk halt.

    Args:
        risk_governor: RiskGovernor instance

    Returns:
        True if trading was resumed
    """
    return risk_governor.resume_trading()
