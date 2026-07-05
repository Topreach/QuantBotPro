"""
Strategy Center Routes
======================
REST API endpoints for the Strategy Center dashboard — strategy status,
toggle, and configuration. Provides real-time strategy data for the UI.
"""

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Body, Depends, Request

from api.middleware import NotFoundException

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_strategy_components(request: Request) -> Dict[str, Any]:
    """Extract strategy-related components from app state."""
    return {
        "strategy_selector": getattr(request.app.state, "strategy_selector", None),
        "position_manager": getattr(request.app.state, "position_manager", None),
        "drift_engine": getattr(request.app.state, "drift_engine", None),
        "rotation_engine": getattr(request.app.state, "rotation_engine", None),
        "ensemble_engine": getattr(request.app.state, "ensemble_engine", None),
    }


# Known strategy names that the frontend expects
STRATEGY_NAMES = [
    "momentum",
    "basis",
    "gamma",
    "cash",
    "grid",
    "meanreversion",
    "arbitrage",
    "scalping",
    "swing",
]


def _build_strategy_status(
    name: str,
    strategy_selector: Any,
    position_manager: Any,
    drift_engine: Any,
) -> Dict[str, Any]:
    """
    Build a status dict for a single strategy in the format the frontend expects.

    Returns:
        Dict with keys: active, pnl, win_rate, signals, sharpe, max_dd, avg_hold
    """
    result: Dict[str, Any] = {
        "active": False,
        "pnl": None,
        "unrealized_pnl": None,
        "win_rate": None,
        "signals": 0,
        "trades": 0,
        "sharpe": None,
        "max_dd": None,
        "avg_hold": None,
    }
    # Check if strategy is registered and generating signals
    if strategy_selector:
        try:
            weight = strategy_selector.current_weights.get(name, 0.0)
            signal = strategy_selector.current_signals.get(name)

            # Active = registered AND generating signals (not just capital allocation)
            if signal is not None:
                result["signals"] = 1
                result["trades"] = 1
                result["active"] = True  # Any strategy generating signals is active

            # Also show capital allocation weight
            result["weight"] = round(weight, 4)
        except Exception:
            pass

    # Get position data for this strategy
    if position_manager:
        try:
            pos = position_manager.get_position(name)
            if pos is not None:
                result["pnl"] = getattr(pos, "total_pnl", None)
                result["unrealized_pnl"] = getattr(pos, "unrealized_pnl", None)
        except Exception:
            pass

    # Get drift/performance data
    if drift_engine:
        try:
            drift_info = drift_engine.get_all_drifts().get(name, {})
            z_score = drift_info.get("z_score", None)
            if z_score is not None:
                # Map Z-score to a rough Sharpe-like metric
                result["sharpe"] = round(float(z_score), 2)

            # Get performance stats if available
            perf = drift_engine.get_strategy_performance(name) if hasattr(drift_engine, "get_strategy_performance") else None
            if perf:
                result["win_rate"] = getattr(perf, "win_rate", None)
                result["max_dd"] = getattr(perf, "max_drawdown", None)
                result["avg_hold"] = getattr(perf, "avg_holding_period", None)
        except Exception:
            pass

    return result


@router.get("/status")
async def get_strategies_status(request: Request):
    """
    Get status for all trading strategies.

    Returns a dict mapping strategy names to their status info:
    {
        "momentum": { "active": bool, "pnl": float, "win_rate": float, ... },
        "basis": { ... },
        ...
    }
    """
    components = _get_strategy_components(request)
    strategy_selector = components["strategy_selector"]
    position_manager = components["position_manager"]
    drift_engine = components["drift_engine"]

    statuses: Dict[str, Dict[str, Any]] = {}

    # If strategy_selector has registered strategies, use those names
    if strategy_selector and hasattr(strategy_selector, "strategy_names"):
        try:
            registered_names = strategy_selector.strategy_names
            if registered_names:
                for name in registered_names:
                    statuses[name] = _build_strategy_status(
                        name, strategy_selector, position_manager, drift_engine
                    )
        except Exception:
            pass

    # Fallback: use known strategy names if none were registered
    if not statuses:
        for name in STRATEGY_NAMES:
            statuses[name] = _build_strategy_status(
                name, strategy_selector, position_manager, drift_engine
            )

    return statuses


@router.post("/toggle")
async def toggle_strategy(
    request: Request,
    body: Dict[str, Any] = Body(...),
):
    """
    Toggle a strategy on/off.

    Request body:
        { "name": "momentum" }

    Returns:
        { "success": true, "active": true/false, "name": "momentum" }
    """
    name = body.get("name", "")
    if not name:
        return {"success": False, "error": "Strategy name is required"}

    components = _get_strategy_components(request)
    strategy_selector = components["strategy_selector"]

    if strategy_selector is None:
        return {
            "success": False,
            "error": "Strategy selector not initialized",
        }

    try:
        # Check if strategy exists
        if hasattr(strategy_selector, "strategy_names"):
            if name not in strategy_selector.strategy_names:
                return {
                    "success": False,
                    "error": f"Strategy '{name}' not found",
                }

        # Toggle: if currently active (weight > 0), set to 0; otherwise set to default weight
        current_weight = strategy_selector.current_weights.get(name, 0.0)
        is_currently_active = current_weight > 0

        if is_currently_active:
            # Deactivate: set weight to 0
            strategy_selector.current_weights[name] = 0.0
            logger.info(f"Strategy '{name}' deactivated")
        else:
            # Activate: set to default weight (equal distribution)
            n_active = sum(1 for w in strategy_selector.current_weights.values() if w > 0)
            active_count = max(n_active, 1)
            default_weight = 1.0 / max(len(strategy_selector.current_weights), 1)

            # Set this strategy's weight
            strategy_selector.current_weights[name] = default_weight

            # If there were other active strategies, redistribute
            if n_active > 0:
                for s_name in strategy_selector.current_weights:
                    if s_name != name and strategy_selector.current_weights[s_name] > 0:
                        strategy_selector.current_weights[s_name] = default_weight

            logger.info(f"Strategy '{name}' activated with weight {default_weight:.2f}")

        return {
            "success": True,
            "active": not is_currently_active,
            "name": name,
        }

    except Exception as e:
        logger.error(f"Error toggling strategy '{name}': {e}")
        return {
            "success": False,
            "error": str(e),
        }
