"""
Backtest Routes
===============
REST API endpoints for running and managing backtests.
"""

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request

from api.middleware import PermissionDependency
from api.models.backtest import (
    BacktestDeleteResponse,
    BacktestListResponse,
    BacktestResultListItem,
    BacktestRunRequest,
    BacktestRunResponse,
    MonteCarloRequest,
    MonteCarloResponse,
    WalkForwardRequest,
    WalkForwardResponse,
)
from api.services.backtest_service import (
    delete_result,
    get_backtest_engine,
    get_result,
    list_results,
    run_backtest,
    run_monte_carlo,
    run_walk_forward,
)
from api.services.rbac_service import Permission

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/run",
    response_model=BacktestRunResponse,
    summary="Run a single-factor backtest",
)
async def backtest_run(
    request: Request,
    body: BacktestRunRequest,
    _=Depends(PermissionDependency(Permission.BACKTEST_RUN)),
):
    """
    Run a backtest for a single factor over the specified date range.

    Requires `backtest:run` permission.
    """
    try:
        engine = get_backtest_engine(request)
        config = body.config.model_dump() if body.config else None
        result = await run_backtest(
            engine=engine,
            factor_name=body.factor_name,
            symbol=body.symbol,
            start_date=body.start_date,
            end_date=body.end_date,
            config=config,
        )
        return result
    except Exception as e:
        logger.error("Backtest run failed: %s", str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Backtest run failed: {str(e)}")


@router.post(
    "/walk-forward",
    response_model=WalkForwardResponse,
    summary="Run a walk-forward backtest",
)
async def backtest_walk_forward(
    request: Request,
    body: WalkForwardRequest,
    _=Depends(PermissionDependency(Permission.BACKTEST_RUN)),
):
    """
    Run a walk-forward backtest with multiple train/test splits.

    Requires `backtest:run` permission.
    """
    try:
        engine = get_backtest_engine(request)
        result = await run_walk_forward(
            engine=engine,
            factor_name=body.factor_name,
            symbol=body.symbol,
            start_date=body.start_date,
            end_date=body.end_date,
            n_splits=body.n_splits,
        )
        return result
    except Exception as e:
        logger.error("Walk-forward backtest failed: %s", str(e), exc_info=True)
        raise HTTPException(
            status_code=500, detail=f"Walk-forward backtest failed: {str(e)}"
        )


@router.get(
    "/results",
    response_model=BacktestListResponse,
    summary="List all saved backtest results",
)
async def backtest_list(
    request: Request,
    _=Depends(PermissionDependency(Permission.BACKTEST_VIEW)),
):
    """
    List all saved backtest results with summary metrics.

    Requires `backtest:view` permission.
    """
    try:
        results = list_results()
        return BacktestListResponse(results=results, total=len(results))
    except Exception as e:
        logger.error("Failed to list backtest results: %s", str(e), exc_info=True)
        raise HTTPException(
            status_code=500, detail=f"Failed to list results: {str(e)}"
        )


@router.get(
    "/results/{result_id}",
    response_model=None,
    summary="Get a specific backtest result",
)
async def backtest_get_result(
    request: Request,
    result_id: str,
    _=Depends(PermissionDependency(Permission.BACKTEST_VIEW)),
):
    """
    Get the full details of a specific backtest result by ID.

    Requires `backtest:view` permission.
    """
    try:
        result = get_result(result_id)
        if result is None:
            raise HTTPException(
                status_code=404, detail=f"Backtest result '{result_id}' not found"
            )
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "Failed to get backtest result %s: %s", result_id, str(e), exc_info=True
        )
        raise HTTPException(
            status_code=500, detail=f"Failed to get result: {str(e)}"
        )


@router.delete(
    "/results/{result_id}",
    response_model=BacktestDeleteResponse,
    summary="Delete a backtest result",
)
async def backtest_delete_result(
    request: Request,
    result_id: str,
    _=Depends(PermissionDependency(Permission.BACKTEST_EXPORT)),
):
    """
    Delete a specific backtest result by ID.

    Requires `backtest:export` permission.
    """
    try:
        deleted = delete_result(result_id)
        if not deleted:
            raise HTTPException(
                status_code=404, detail=f"Backtest result '{result_id}' not found"
            )
        return BacktestDeleteResponse(
            success=True, message=f"Result '{result_id}' deleted"
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "Failed to delete backtest result %s: %s",
            result_id,
            str(e),
            exc_info=True,
        )
        raise HTTPException(
            status_code=500, detail=f"Failed to delete result: {str(e)}"
        )


@router.post(
    "/monte-carlo",
    response_model=MonteCarloResponse,
    summary="Run a Monte Carlo simulation",
)
async def backtest_monte_carlo(
    request: Request,
    body: MonteCarloRequest,
    _=Depends(PermissionDependency(Permission.BACKTEST_RUN)),
):
    """
    Run a Monte Carlo simulation for a given strategy and symbol.

    Generates multiple random walk simulations to estimate
    risk/reward distribution, VaR, CVaR, and probability of profit.

    Requires `backtest:run` permission.
    """
    try:
        engine = get_backtest_engine(request)
        result = await run_monte_carlo(
            engine=engine,
            symbol=body.symbol,
            strategy=body.strategy,
            num_simulations=body.num_simulations,
            forecast_days=body.forecast_days,
            initial_capital=body.initial_capital,
            config=body.config.model_dump() if body.config else None,
        )
        return result
    except Exception as e:
        logger.error("Monte Carlo simulation failed: %s", str(e), exc_info=True)
        raise HTTPException(
            status_code=500, detail=f"Monte Carlo simulation failed: {str(e)}"
        )
