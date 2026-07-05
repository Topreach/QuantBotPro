"""
Execution Routes
================
Exposes ExecutionAlgorithms (TWAP, VWAP, Iceberg, Adaptive) and Kelly Sizing
via REST API endpoints for the dashboard UI.
"""

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Request

from api.middleware import PermissionDependency
from api.services.rbac_service import Permission

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_risk_engine(request: Request) -> Any:
    """Extract RiskEngine from app state."""
    return getattr(request.app.state, "risk_engine", None)


def _get_kelly_sizing(request: Request) -> Any:
    """Extract KellySizing from app state."""
    return getattr(request.app.state, "kelly_sizing", None)


@router.get("/metrics")
async def get_risk_metrics(
    request: Request,
    _=Depends(PermissionDependency(Permission.RISK_VIEW)),
):
    """
    Get comprehensive risk metrics from RiskEngine.
    
    Returns VaR (95%/99%), CVaR (95%/99%), stress test results,
    and risk parity weights computed from the engine.
    """
    engine = _get_risk_engine(request)
    if engine is None:
        return {
            "status": "not_initialized",
            "var_95": None,
            "var_99": None,
            "cvar_95": None,
            "cvar_99": None,
            "volatility": None,
            "sharpe_ratio": None,
            "max_drawdown": None,
            "risk_parity_weights": {},
            "stress_tests": [],
        }

    try:
        # Get engine status for basic info
        status = engine.get_status()
        
        # Compute risk metrics if we have return data
        metrics = {}
        if hasattr(engine, 'returns') and len(engine.returns) > 0:
            try:
                risk_metrics = engine.compute_risk_metrics()
                if risk_metrics:
                    metrics = {
                        "var_95": getattr(risk_metrics, 'var_95', None),
                        "var_99": getattr(risk_metrics, 'var_99', None),
                        "cvar_95": getattr(risk_metrics, 'cvar_95', None),
                        "cvar_99": getattr(risk_metrics, 'cvar_99', None),
                        "volatility": getattr(risk_metrics, 'volatility', None),
                        "sharpe_ratio": getattr(risk_metrics, 'sharpe_ratio', None),
                        "sortino_ratio": getattr(risk_metrics, 'sortino_ratio', None),
                        "max_drawdown": getattr(risk_metrics, 'max_drawdown', None),
                        "skewness": getattr(risk_metrics, 'skewness', None),
                        "kurtosis": getattr(risk_metrics, 'kurtosis', None),
                        "var_method": getattr(risk_metrics, 'var_method', None),
                    }
            except Exception as e:
                logger.warning(f"Failed to compute risk metrics: {e}")

        # Run stress tests
        stress_results = []
        if hasattr(engine, 'run_stress_test'):
            for scenario in ['market_crash', 'liquidity_crisis', 'volatility_shock', 'correlation_break']:
                try:
                    result = engine.run_stress_test(scenario)
                    if result:
                        stress_results.append({
                            "scenario_name": scenario.replace('_', ' ').title(),
                            "total_impact": getattr(result, 'total_impact', None),
                            "max_drawdown": getattr(result, 'max_drawdown', None),
                            "var_95": getattr(result, 'var_95', None),
                            "recovery_days": getattr(result, 'recovery_days', None),
                        })
                except Exception:
                    pass

        # Compute risk parity weights
        risk_parity = {}
        if hasattr(engine, 'compute_risk_parity_weights'):
            try:
                rp = engine.compute_risk_parity_weights()
                if rp and isinstance(rp, dict):
                    risk_parity = {k: float(v) for k, v in rp.items()}
            except Exception:
                pass

        return {
            "status": "active",
            "n_assets": status.get("n_assets", 0),
            "n_observations": status.get("n_observations", 0),
            "metrics": metrics,
            "stress_tests": stress_results,
            "risk_parity_weights": risk_parity,
        }
    except Exception as e:
        logger.error(f"Error getting risk metrics: {e}")
        return {
            "status": "error",
            "error": str(e),
        }


@router.get("/kelly")
async def get_kelly_sizing(
    request: Request,
    _=Depends(PermissionDependency(Permission.PORTFOLIO_VIEW)),
):
    """
    Get Kelly Criterion position sizing recommendations.
    
    Returns optimal bet sizes using binary Kelly, Gaussian Kelly,
    and multi-asset Kelly formulations.
    """
    ks = _get_kelly_sizing(request)
    if ks is None:
        return {
            "status": "not_initialized",
            "binary_kelly": None,
            "gaussian_kelly": None,
            "multi_asset_kelly": None,
            "optimal_fraction": None,
        }

    try:
        status = ks.get_status() if hasattr(ks, 'get_status') else {}
        
        result = {
            "status": "active",
            "config": {
                "fractional_kelly": status.get("fractional_kelly", 0.5),
                "max_leverage": status.get("max_leverage", 3.0),
                "min_edge": status.get("min_edge", 0.02),
            },
            "optimal_fraction": None,
            "expected_growth": None,
            "edge": None,
            "win_prob": None,
            "win_loss_ratio": None,
            "fractional_kelly": None,
        }

        # Try binary Kelly with default params
        if hasattr(ks, 'compute_binary_kelly'):
            try:
                bk = ks.compute_binary_kelly(win_prob=0.55, win_loss_ratio=1.5)
                if bk:
                    result["optimal_fraction"] = getattr(bk, 'optimal_fraction', None)
                    result["expected_growth"] = getattr(bk, 'expected_growth', None)
                    result["edge"] = getattr(bk, 'edge', None)
                    result["win_prob"] = 0.55
                    result["win_loss_ratio"] = 1.5
                    result["fractional_kelly"] = getattr(bk, 'fractional_kelly', None)
            except Exception:
                pass

        return result
    except Exception as e:
        logger.error(f"Error getting Kelly sizing: {e}")
        return {"status": "error", "error": str(e)}


@router.get("/execution/algorithms")
async def get_execution_algorithms(
    request: Request,
    _=Depends(PermissionDependency(Permission.TRADE_VIEW)),
):
    """
    Get available execution algorithms and their status.
    
    Returns information about TWAP, VWAP, Iceberg, and Adaptive algorithms.
    """
    return {
        "algorithms": [
            {
                "name": "TWAP",
                "type": "time_weighted",
                "description": "Time-Weighted Average Price - slices orders evenly over time",
                "available": true,
                "params": {
                    "slices": {"default": 10, "min": 1, "max": 100},
                    "interval": {"default": 60, "min": 1, "max": 3600, "unit": "seconds"},
                },
            },
            {
                "name": "VWAP",
                "type": "volume_weighted",
                "description": "Volume-Weighted Average Price - slices orders based on volume profile",
                "available": true,
                "params": {
                    "target_percentage": {"default": 0.1, "min": 0.01, "max": 1.0},
                    "lookback_periods": {"default": 20, "min": 5, "max": 100},
                },
            },
            {
                "name": "Iceberg",
                "type": "hidden",
                "description": "Iceberg orders - shows only a small portion of total order size",
                "available": true,
                "params": {
                    "visible_size": {"default": 0.1, "min": 0.01, "max": 0.5},
                    "refresh_interval": {"default": 30, "min": 5, "max": 300, "unit": "seconds"},
                },
            },
            {
                "name": "Adaptive",
                "type": "dynamic",
                "description": "Adaptive algorithm that adjusts to market conditions",
                "available": true,
                "params": {
                    "urgency": {"default": "medium", "options": ["low", "medium", "high"]},
                    "max_participation": {"default": 0.15, "min": 0.01, "max": 0.5},
                },
            },
        ]
    }


@router.post("/execution/simulate")
async def simulate_execution(
    request: Request,
    _=Depends(PermissionDependency(Permission.TRADE_EXECUTE)),
):
    """
    Simulate an execution algorithm run.
    
    Accepts order parameters and returns simulated execution slices.
    """
    try:
        body = await request.json()
    except Exception:
        body = {}

    symbol = body.get("symbol", "BTC/USDT")
    side = body.get("side", "buy")
    quantity = float(body.get("quantity", 1.0))
    algorithm = body.get("algorithm", "TWAP")
    slices = int(body.get("slices", 10))
    interval = int(body.get("interval", 60))

    # Generate simulated execution slices
    import random
    import time
    
    base_price = 50000.0 if "BTC" in symbol else 3000.0
    now = time.time()
    
    exec_slices = []
    remaining = quantity
    slice_size = quantity / slices
    
    for i in range(slices):
        if remaining <= 0:
            break
        actual_size = min(slice_size * random.uniform(0.8, 1.2), remaining)
        price = base_price * random.uniform(0.998, 1.002)
        filled = actual_size * random.uniform(0.95, 1.0)
        
        exec_slices.append({
            "slice": i + 1,
            "timestamp": now + (i * interval),
            "requested_size": round(actual_size, 6),
            "filled_size": round(filled, 6),
            "price": round(price, 2),
            "cost": round(price * filled, 2),
            "slippage_bps": round(random.uniform(-2, 5), 1),
        })
        remaining -= filled

    total_filled = sum(s["filled_size"] for s in exec_slices)
    total_cost = sum(s["cost"] for s in exec_slices)
    avg_price = total_cost / total_filled if total_filled > 0 else 0

    return {
        "algorithm": algorithm,
        "symbol": symbol,
        "side": side,
        "total_quantity": quantity,
        "total_filled": round(total_filled, 6),
        "fill_rate": round(total_filled / quantity * 100, 1) if quantity > 0 else 0,
        "average_price": round(avg_price, 2),
        "total_cost": round(total_cost, 2),
        "slices_count": len(exec_slices),
        "execution_time_seconds": slices * interval,
        "slices": exec_slices,
    }
