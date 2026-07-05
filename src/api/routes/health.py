"""
Health Routes
=============
System health check and self-evaluation dashboard endpoints.
"""

import logging
import time
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, Path, Query, Request

from api.services.health_service import (
    get_component_health,
    get_health_status,
    run_all_checks,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_health_check(request: Request) -> Any:
    """Extract health check from app state."""
    return getattr(request.app.state, "health_check", None)


def _get_engine_components(request: Request) -> Dict[str, Any]:
    """Extract engine components from app state."""
    return {
        "ensemble_engine": getattr(request.app.state, "ensemble_engine", None),
        "continuous_learner": getattr(request.app.state, "continuous_learner", None),
        "strategy_selector": getattr(request.app.state, "strategy_selector", None),
        "risk_governor": getattr(request.app.state, "risk_governor", None),
        "meta_learner": getattr(request.app.state, "meta_learner", None),
        "meta_drift_monitor": getattr(request.app.state, "meta_drift_monitor", None),
        "rotation_engine": getattr(request.app.state, "rotation_engine", None),
        "drift_engine": getattr(request.app.state, "drift_engine", None),
        "allocator": getattr(request.app.state, "allocator", None),
        "model_registry": getattr(request.app.state, "model_registry", None),
        "prediction_audit": getattr(request.app.state, "prediction_audit", None),
        "cross_asset_features": getattr(request.app.state, "cross_asset_features", None),
    }


@router.get("")
async def health_check(request: Request):
    """
    Quick health check endpoint (unauthenticated).

    Returns overall system health status.
    """
    hc = _get_health_check(request)
    if hc is None:
        return {"status": "healthy", "detail": "No health checks registered"}
    return await get_health_status(hc)


@router.get("/components")
async def all_components(request: Request):
    """
    Run health checks on all components and return detailed results.
    """
    hc = _get_health_check(request)
    if hc is None:
        return {"status": "healthy", "components": {}}
    return await run_all_checks(hc)


@router.get("/components/{component_id}")
async def component_health(
    request: Request,
    component_id: str = Path(..., description="Component identifier"),
):
    """
    Get health status for a specific component.
    """
    hc = _get_health_check(request)
    if hc is None:
        return {"component": component_id, "status": "unknown"}
    return await get_component_health(hc, component_id)


# -------------------------------------------------------------------
# Self-Evaluation Dashboard Endpoints
# -------------------------------------------------------------------


@router.get("/dashboard")
async def self_evaluation_dashboard(request: Request):
    """
    Self-evaluation dashboard aggregating all system metrics.

    Returns a comprehensive view of system health, prediction accuracy,
    model performance, risk status, and execution quality.
    """
    components = _get_engine_components(request)
    now = time.time()

    dashboard = {
        "timestamp": now,
        "overall_health": "unknown",
        "scores": {},
        "alerts": [],
        "components": {},
    }

    # 1. Ensemble Engine Status
    ee = components.get("ensemble_engine")
    if ee and hasattr(ee, "get_status"):
        try:
            ee_status = ee.get_status()
            dashboard["components"]["ensemble_engine"] = {
                "status": "healthy",
                "n_models": ee_status.get("n_models", 0),
                "total_predictions": ee_status.get("total_predictions", 0),
                "overall_accuracy": ee_status.get("overall_accuracy", 0),
                "horizons": ee_status.get("horizons", {}),
            }
            acc = ee_status.get("overall_accuracy", 0)
            dashboard["scores"]["prediction_accuracy"] = round(acc * 100, 1)
            if acc < 0.4:
                dashboard["alerts"].append({
                    "severity": "warning",
                    "component": "ensemble_engine",
                    "message": f"Low prediction accuracy: {acc:.1%}",
                })
        except Exception as e:
            dashboard["components"]["ensemble_engine"] = {"status": "error", "detail": str(e)}

    # 2. Continuous Learner Status
    cl = components.get("continuous_learner")
    if cl and hasattr(cl, "get_status"):
        try:
            cl_status = cl.get_status()
            dashboard["components"]["continuous_learner"] = {
                "status": "healthy",
                "n_models": cl_status.get("n_models", 0),
                "n_trades": cl_status.get("n_trades", 0),
                "drift_detected": cl_status.get("drift_detected", False),
            }
        except Exception as e:
            dashboard["components"]["continuous_learner"] = {"status": "error", "detail": str(e)}

    # 3. Meta-Learner Status
    ml = components.get("meta_learner")
    if ml and hasattr(ml, "get_status"):
        try:
            ml_status = ml.get_status()
            dashboard["components"]["meta_learner"] = {
                "status": "healthy",
                "is_trained": ml_status.get("is_trained", False),
                "n_samples": ml_status.get("n_samples", 0),
                "accuracy": ml_status.get("accuracy", 0),
                "online_active": ml_status.get("online_active", False),
            }
            if ml_status.get("is_trained", False):
                dashboard["scores"]["meta_learner_accuracy"] = round(
                    ml_status.get("accuracy", 0) * 100, 1
                )
        except Exception as e:
            dashboard["components"]["meta_learner"] = {"status": "error", "detail": str(e)}

    # 4. Risk Governor Status
    rg = components.get("risk_governor")
    if rg and hasattr(rg, "get_status"):
        try:
            rg_status = rg.get_status()
            dashboard["components"]["risk_governor"] = {
                "status": "healthy",
                "trading_halted": rg_status.get("trading_halted", False),
                "drawdown": rg_status.get("current_drawdown", 0),
                "exposure": rg_status.get("current_exposure", 0),
                "daily_pnl": rg_status.get("daily_pnl", 0),
            }
            if rg_status.get("trading_halted", False):
                dashboard["alerts"].append({
                    "severity": "critical",
                    "component": "risk_governor",
                    "message": "Trading is halted by risk governor",
                })
            dd = rg_status.get("current_drawdown", 0)
            if dd > 0.15:
                dashboard["alerts"].append({
                    "severity": "warning",
                    "component": "risk_governor",
                    "message": f"High drawdown: {dd:.1%}",
                })
        except Exception as e:
            dashboard["components"]["risk_governor"] = {"status": "error", "detail": str(e)}

    # 5. Meta-Drift Monitor
    mdm = components.get("meta_drift_monitor")
    if mdm and hasattr(mdm, "get_status"):
        try:
            mdm_status = mdm.get_status()
            dashboard["components"]["meta_drift_monitor"] = {
                "status": "healthy",
                "confidence": mdm_status.get("confidence", 1.0),
                "in_fallback": mdm_status.get("in_fallback", False),
                "drift_detected": mdm_status.get("drift_detected", False),
            }
            dashboard["scores"]["system_confidence"] = round(
                mdm_status.get("confidence", 1.0) * 100, 1
            )
            if mdm_status.get("in_fallback", False):
                dashboard["alerts"].append({
                    "severity": "warning",
                    "component": "meta_drift_monitor",
                    "message": "System in fallback mode due to drift",
                })
        except Exception as e:
            dashboard["components"]["meta_drift_monitor"] = {"status": "error", "detail": str(e)}

    # 6. Strategy Selector Status
    ss = components.get("strategy_selector")
    if ss and hasattr(ss, "get_allocation_summary"):
        try:
            alloc = ss.get_allocation_summary()
            dashboard["components"]["strategy_selector"] = {
                "status": "healthy",
                "n_strategies": alloc.get("n_strategies", 0),
                "active_strategies": alloc.get("active_strategies", 0),
                "top_strategies": alloc.get("top_strategies", []),
            }
        except Exception as e:
            dashboard["components"]["strategy_selector"] = {"status": "error", "detail": str(e)}

    # 7. Model Registry Status
    mr = components.get("model_registry")
    if mr and hasattr(mr, "get_model_summary"):
        try:
            mr_summary = mr.get_model_summary()
            dashboard["components"]["model_registry"] = {
                "status": "healthy",
                "n_models": mr_summary.get("n_models", 0),
                "active_models": mr_summary.get("active_models", 0),
                "degraded_models": mr_summary.get("degraded_models", 0),
            }
            if mr_summary.get("degraded_models", 0) > 0:
                dashboard["alerts"].append({
                    "severity": "warning",
                    "component": "model_registry",
                    "message": f"{mr_summary['degraded_models']} model(s) in degraded state",
                })
        except Exception as e:
            dashboard["components"]["model_registry"] = {"status": "error", "detail": str(e)}

    # 8. Prediction Audit Status
    pa = components.get("prediction_audit")
    if pa and hasattr(pa, "get_status"):
        try:
            pa_status = pa.get_status()
            dashboard["components"]["prediction_audit"] = {
                "status": "healthy",
                "n_records": pa_status.get("n_records", 0),
                "storage_path": pa_status.get("storage_path", ""),
            }
        except Exception as e:
            dashboard["components"]["prediction_audit"] = {"status": "error", "detail": str(e)}

    # 9. Cross-Asset Features Status
    caf = components.get("cross_asset_features")
    if caf and hasattr(caf, "get_status"):
        try:
            caf_status = caf.get_status()
            dashboard["components"]["cross_asset_features"] = {
                "status": "healthy",
                "n_symbols": caf_status.get("n_tracked_symbols", 0),
                "n_correlations": caf_status.get("n_correlations", 0),
                "top_leaders": caf_status.get("top_leaders", []),
                "top_laggards": caf_status.get("top_laggards", []),
            }
        except Exception as e:
            dashboard["components"]["cross_asset_features"] = {"status": "error", "detail": str(e)}

    # 10. Overall Health Score
    health_scores = [
        v for k, v in dashboard["scores"].items()
        if isinstance(v, (int, float))
    ]
    if health_scores:
        dashboard["overall_health"] = round(
            sum(health_scores) / len(health_scores), 1
        )
    else:
        dashboard["overall_health"] = 50.0

    # Count alerts by severity
    severity_order = {"critical": 3, "warning": 2, "info": 1}
    dashboard["alert_summary"] = {
        "total": len(dashboard["alerts"]),
        "critical": sum(1 for a in dashboard["alerts"] if a["severity"] == "critical"),
        "warning": sum(1 for a in dashboard["alerts"] if a["severity"] == "warning"),
        "info": sum(1 for a in dashboard["alerts"] if a["severity"] == "info"),
    }

    return dashboard


@router.get("/metrics")
async def system_metrics(request: Request):
    """
    Get detailed system metrics for Prometheus/Grafana.

    Returns numeric metrics suitable for time-series monitoring.
    """
    components = _get_engine_components(request)
    metrics: Dict[str, Any] = {
        "timestamp": time.time(),
        "metrics": {},
    }

    # Ensemble accuracy
    ee = components.get("ensemble_engine")
    if ee and hasattr(ee, "get_accuracy"):
        try:
            acc = ee.get_accuracy()
            metrics["metrics"]["ensemble_total_predictions"] = acc.get("total_predictions", 0)
            metrics["metrics"]["ensemble_accuracy"] = acc.get("accuracy", 0)
        except Exception:
            pass

    # Horizon accuracy
    if ee and hasattr(ee, "get_horizon_accuracy"):
        try:
            ha = ee.get_horizon_accuracy()
            for horizon, stats in ha.items():
                metrics["metrics"][f"horizon_{horizon}_accuracy"] = stats.get("accuracy", 0)
                metrics["metrics"][f"horizon_{horizon}_total"] = stats.get("total_predictions", 0)
        except Exception:
            pass

    # Meta-learner
    ml = components.get("meta_learner")
    if ml and hasattr(ml, "get_status"):
        try:
            ml_status = ml.get_status()
            metrics["metrics"]["meta_learner_accuracy"] = ml_status.get("accuracy", 0)
            metrics["metrics"]["meta_learner_samples"] = ml_status.get("n_samples", 0)
        except Exception:
            pass

    # Risk governor
    rg = components.get("risk_governor")
    if rg and hasattr(rg, "get_status"):
        try:
            rg_status = rg.get_status()
            metrics["metrics"]["risk_drawdown"] = rg_status.get("current_drawdown", 0)
            metrics["metrics"]["risk_exposure"] = rg_status.get("current_exposure", 0)
            metrics["metrics"]["risk_daily_pnl"] = rg_status.get("daily_pnl", 0)
            metrics["metrics"]["risk_sharpe"] = rg_status.get("sharpe_ratio", 0)
        except Exception:
            pass

    # Meta-drift confidence
    mdm = components.get("meta_drift_monitor")
    if mdm and hasattr(mdm, "get_status"):
        try:
            mdm_status = mdm.get_status()
            metrics["metrics"]["system_confidence"] = mdm_status.get("confidence", 1.0)
        except Exception:
            pass

    return metrics
