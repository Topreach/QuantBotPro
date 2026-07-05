"""
Health Service
==============
Wraps HealthCheck for API consumption.
"""

import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)


async def get_health_status(health_check: Any) -> Dict[str, Any]:
    """
    Get overall system health status.

    Args:
        health_check: HealthCheck instance

    Returns:
        Dict with health status
    """
    status = health_check.get_system_status()
    return {
        "status": status.get("status", "unknown"),
        "timestamp": status.get("timestamp", 0),
        "n_checks": status.get("n_checks", 0),
        "n_healthy": status.get("n_healthy", 0),
        "n_degraded": status.get("n_degraded", 0),
        "n_unhealthy": status.get("n_unhealthy", 0),
        "unhealthy_components": status.get("unhealthy_components", []),
    }


async def get_component_health(
    health_check: Any,
    component_id: str,
) -> Dict[str, Any]:
    """
    Get health status for a specific component.

    Args:
        health_check: HealthCheck instance
        component_id: Component identifier

    Returns:
        Dict with component health status
    """
    result = health_check.get_component_status(component_id)
    if result is None:
        # Run the check if no cached result
        result = await health_check.run_check(component_id)

    return result


async def run_all_checks(health_check: Any) -> Dict[str, Any]:
    """
    Run all health checks and return results.

    Args:
        health_check: HealthCheck instance

    Returns:
        Dict with all health check results
    """
    return await health_check.run_all_checks()
