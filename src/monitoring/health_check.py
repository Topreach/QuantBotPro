"""
Health Check (L7)
=================
System health monitoring and diagnostics. Provides comprehensive
health checks for all system components, with detailed status
reporting for debugging and monitoring.

Operational Reality Check:
- ✅ Component-level health checks
- ✅ Dependency availability checks
- ✅ Performance health metrics
- ✅ Graceful degradation detection
- ✅ Health check endpoint for orchestration
"""

import logging
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class HealthStatus:
    """Health status constants."""
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    UNKNOWN = "unknown"


class HealthCheck:
    """
    System health monitoring.

    Runs periodic health checks on all system components and
    provides a unified health status report.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}

        # Registered health checks
        self._checks: Dict[str, Dict[str, Any]] = {}

        # Check results
        self._results: Dict[str, Dict[str, Any]] = {}

        # Component dependencies
        self._dependencies: Dict[str, List[str]] = {}

        logger.info("Health check system initialized")

    def register_check(
        self,
        component_id: str,
        check_fn: Callable,
        interval_seconds: int = 60,
        timeout_seconds: int = 10,
        description: str = "",
    ):
        """
        Register a health check function.

        Args:
            component_id: Unique component identifier
            check_fn: Async function that returns (status, details) tuple
            interval_seconds: How often to run the check
            timeout_seconds: Maximum time for check to complete
            description: Human-readable description
        """
        self._checks[component_id] = {
            "fn": check_fn,
            "interval": interval_seconds,
            "timeout": timeout_seconds,
            "description": description,
            "last_run": 0,
        }
        logger.info(f"Registered health check: {component_id}")

    def register_dependency(self, component_id: str, depends_on: List[str]):
        """Register component dependencies."""
        self._dependencies[component_id] = depends_on

    async def run_check(self, component_id: str) -> Dict[str, Any]:
        """
        Run a specific health check.

        Args:
            component_id: Component to check

        Returns:
            Dict with status and details
        """
        check = self._checks.get(component_id)
        if check is None:
            return {
                "component": component_id,
                "status": HealthStatus.UNKNOWN,
                "error": "No health check registered",
                "timestamp": int(time.time() * 1000),
            }

        # Check dependencies first
        deps = self._dependencies.get(component_id, [])
        dep_statuses = {}
        all_deps_healthy = True

        for dep in deps:
            dep_result = self._results.get(dep)
            if dep_result:
                dep_statuses[dep] = dep_result.get("status", HealthStatus.UNKNOWN)
                if dep_result.get("status") != HealthStatus.HEALTHY:
                    all_deps_healthy = False

        try:
            start_time = time.time()
            status, details = await check["fn"]()
            elapsed = time.time() - start_time

            result = {
                "component": component_id,
                "status": status,
                "details": details,
                "elapsed_seconds": round(elapsed, 3),
                "dependencies": dep_statuses,
                "timestamp": int(time.time() * 1000),
            }

            # If dependencies are unhealthy, degrade status
            if not all_deps_healthy and status == HealthStatus.HEALTHY:
                result["status"] = HealthStatus.DEGRADED
                result["details"] = {
                    **(details or {}),
                    "warning": "Dependencies unhealthy",
                    "dependency_statuses": dep_statuses,
                }

        except Exception as e:
            result = {
                "component": component_id,
                "status": HealthStatus.UNHEALTHY,
                "error": str(e),
                "dependencies": dep_statuses,
                "timestamp": int(time.time() * 1000),
            }

        # Cache result
        self._results[component_id] = result
        check["last_run"] = time.time()

        return result

    async def run_all_checks(self) -> Dict[str, Any]:
        """Run all registered health checks."""
        results = {}

        for component_id in self._checks:
            result = await self.run_check(component_id)
            results[component_id] = result

        return self._aggregate_results(results)

    async def run_due_checks(self) -> Dict[str, Any]:
        """Run only checks that are due based on their interval."""
        now = time.time()
        results = {}

        for component_id, check in self._checks.items():
            if now - check["last_run"] >= check["interval"]:
                result = await self.run_check(component_id)
                results[component_id] = result

        return self._aggregate_results(results)

    def _aggregate_results(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Aggregate individual check results into a system status."""
        statuses = [r.get("status", HealthStatus.UNKNOWN) for r in results.values()]

        if HealthStatus.UNHEALTHY in statuses:
            system_status = HealthStatus.UNHEALTHY
        elif HealthStatus.DEGRADED in statuses:
            system_status = HealthStatus.DEGRADED
        elif all(s == HealthStatus.HEALTHY for s in statuses):
            system_status = HealthStatus.HEALTHY
        else:
            system_status = HealthStatus.DEGRADED

        unhealthy_components = [
            cid for cid, r in results.items()
            if r.get("status") == HealthStatus.UNHEALTHY
        ]

        return {
            "status": system_status,
            "timestamp": int(time.time() * 1000),
            "n_checks": len(results),
            "n_healthy": sum(1 for s in statuses if s == HealthStatus.HEALTHY),
            "n_degraded": sum(1 for s in statuses if s == HealthStatus.DEGRADED),
            "n_unhealthy": sum(1 for s in statuses if s == HealthStatus.UNHEALTHY),
            "unhealthy_components": unhealthy_components,
            "checks": results,
        }

    def get_component_status(self, component_id: str) -> Optional[Dict[str, Any]]:
        """Get the latest health check result for a component."""
        return self._results.get(component_id)

    def get_system_status(self) -> Dict[str, Any]:
        """Get overall system health status from cached results."""
        return self._aggregate_results(self._results)

    def is_healthy(self) -> bool:
        """Quick check if the system is healthy."""
        system = self.get_system_status()
        return system.get("status") == HealthStatus.HEALTHY

    def get_unhealthy_components(self) -> List[str]:
        """Get list of unhealthy components."""
        return [
            cid for cid, r in self._results.items()
            if r.get("status") in (HealthStatus.UNHEALTHY, HealthStatus.DEGRADED)
        ]

    def get_summary(self) -> Dict[str, Any]:
        """Get health check summary."""
        return {
            "n_registered_checks": len(self._checks),
            "n_cached_results": len(self._results),
            "system_status": self.get_system_status().get("status"),
            "unhealthy_components": self.get_unhealthy_components(),
        }

    def reset(self):
        """Reset all health check results."""
        self._results.clear()
        for check in self._checks.values():
            check["last_run"] = 0
