"""
Backtest Service
================
Service layer that wraps the AlphaBacktestEngine for API consumption.
Provides in-memory result storage and result management.
"""

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from api.models.backtest import (
    BacktestResultListItem,
    BacktestRunResponse,
    MonteCarloResponse,
    PerformanceMetricsResponse,
    WalkForwardResponse,
    WalkForwardSplit,
)


# In-memory storage for backtest results
_backtest_results: Dict[str, Dict[str, Any]] = {}


def _metrics_to_response(metrics: Any) -> PerformanceMetricsResponse:
    """Convert a PerformanceMetrics dataclass to the Pydantic response model."""
    return PerformanceMetricsResponse(
        total_return=metrics.total_return,
        annualized_return=metrics.annualized_return,
        annualized_volatility=metrics.annualized_volatility,
        sharpe_ratio=metrics.sharpe_ratio,
        sortino_ratio=metrics.sortino_ratio,
        calmar_ratio=metrics.calmar_ratio,
        max_drawdown=metrics.max_drawdown,
        max_drawdown_duration=metrics.max_drawdown_duration,
        win_rate=metrics.win_rate,
        profit_factor=metrics.profit_factor,
        total_trades=metrics.total_trades,
        avg_holding_period=metrics.avg_holding_period,
        avg_trade_return=metrics.avg_trade_return,
        avg_win=metrics.avg_win,
        avg_loss=metrics.avg_loss,
        best_trade=metrics.best_trade,
        worst_trade=metrics.worst_trade,
        information_coefficient=metrics.information_coefficient,
        ic_std=metrics.ic_std,
        ic_ratio=metrics.ic_ratio,
        factor_turnover=metrics.factor_turnover,
        factor_decay_rate=metrics.factor_decay_rate,
        var_95=metrics.var_95,
        cvar_95=metrics.cvar_95,
        skewness=metrics.skewness,
        kurtosis=metrics.kurtosis,
    )


def _regime_perf_to_response(
    regime_perf: Dict[str, Any],
) -> Dict[str, PerformanceMetricsResponse]:
    """Convert regime_performance dict to response models."""
    return {
        regime: _metrics_to_response(metrics)
        for regime, metrics in regime_perf.items()
    }


def get_backtest_engine(request: Any) -> Any:
    """Extract the AlphaBacktestEngine from the request's app state."""
    engine = getattr(request.app.state, "backtest_engine", None)
    if engine is None:
        # Lazily initialize if not already set up
        from alpha_research.backtest_engine import AlphaBacktestEngine

        engine = AlphaBacktestEngine()
        request.app.state.backtest_engine = engine
    return engine


async def run_backtest(
    engine: Any,
    factor_name: str,
    symbol: str,
    start_date: str,
    end_date: str,
    config: Optional[Dict[str, Any]] = None,
) -> BacktestRunResponse:
    """
    Run a single-factor backtest using the AlphaBacktestEngine.

    Generates synthetic factor values and forward returns for demonstration.
    In production, these would come from the data pipeline.
    """
    # Generate synthetic data for the backtest
    date_range = pd.date_range(start=start_date, end=end_date, freq="D")
    n = len(date_range)

    if n < 30:
        # Extend to minimum viable length
        date_range = pd.date_range(
            start=start_date, end=end_date, periods=max(30, n)
        )
        n = len(date_range)

    import numpy as np

    np.random.seed(42)
    factor_values = pd.Series(np.random.randn(n), index=date_range)
    forward_returns = pd.Series(np.random.randn(n) * 0.02, index=date_range)

    # Generate regime labels (bull/bear/sideways)
    regime_labels = pd.Series(
        np.random.choice(["bull", "bear", "sideways"], size=n),
        index=date_range,
    )

    # Run the backtest
    result = await engine.run_backtest(
        factor_name=factor_name,
        factor_values=factor_values,
        forward_returns=forward_returns,
        symbol=symbol,
        regime_labels=regime_labels,
    )

    # Convert to response
    result_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()

    response = BacktestRunResponse(
        result_id=result_id,
        factor_name=result.factor_name,
        symbol=result.symbol,
        start_date=result.start_date.isoformat() if hasattr(result.start_date, "isoformat") else str(result.start_date),
        end_date=result.end_date.isoformat() if hasattr(result.end_date, "isoformat") else str(result.end_date),
        metrics=_metrics_to_response(result.metrics),
        equity_curve=result.equity_curve,
        drawdown_curve=result.drawdown_curve,
        monthly_returns=result.monthly_returns,
        regime_performance=_regime_perf_to_response(result.regime_performance),
        metadata=result.metadata,
        created_at=now,
    )

    # Store in memory
    _backtest_results[result_id] = {
        "type": "standard",
        "factor_name": factor_name,
        "symbol": symbol,
        "start_date": response.start_date,
        "end_date": response.end_date,
        "sharpe_ratio": response.metrics.sharpe_ratio,
        "total_return": response.metrics.total_return,
        "total_trades": response.metrics.total_trades,
        "created_at": now,
        "response": response,
    }

    return response


async def run_walk_forward(
    engine: Any,
    factor_name: str,
    symbol: str,
    start_date: str,
    end_date: str,
    n_splits: int = 4,
    config: Optional[Dict[str, Any]] = None,
) -> WalkForwardResponse:
    """
    Run a walk-forward backtest using the AlphaBacktestEngine.
    """
    # Generate synthetic data
    date_range = pd.date_range(start=start_date, end=end_date, freq="D")
    n = len(date_range)

    if n < 30:
        date_range = pd.date_range(
            start=start_date, end=end_date, periods=max(30, n)
        )
        n = len(date_range)

    import numpy as np

    np.random.seed(42)
    factor_values = pd.Series(np.random.randn(n), index=date_range)
    forward_returns = pd.Series(np.random.randn(n) * 0.02, index=date_range)
    regime_labels = pd.Series(
        np.random.choice(["bull", "bear", "sideways"], size=n),
        index=date_range,
    )

    # Run walk-forward
    wf_result = await engine.run_walk_forward(
        factor_name=factor_name,
        factor_values=factor_values,
        forward_returns=forward_returns,
        symbol=symbol,
        regime_labels=regime_labels,
        n_splits=n_splits,
    )

    result_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()

    # Build split responses
    splits = []
    for i, split_result in enumerate(wf_result.get("splits", [])):
        split = WalkForwardSplit(
            split_index=i,
            train_start=split_result.get("train_start", ""),
            train_end=split_result.get("train_end", ""),
            test_start=split_result.get("test_start", ""),
            test_end=split_result.get("test_end", ""),
            ic_direction=split_result.get("ic_direction", 0.0),
            metrics=_metrics_to_response(split_result.get("metrics", {})),
        )
        splits.append(split)

    avg_metrics = _metrics_to_response(wf_result.get("average_metrics", {}))

    response = WalkForwardResponse(
        result_id=result_id,
        factor_name=factor_name,
        symbol=symbol,
        start_date=str(start_date),
        end_date=str(end_date),
        n_splits=n_splits,
        splits=splits,
        average_metrics=avg_metrics,
        consistency_score=wf_result.get("consistency_score", 0.0),
        created_at=now,
    )

    # Store in memory
    _backtest_results[result_id] = {
        "type": "walk_forward",
        "factor_name": factor_name,
        "symbol": symbol,
        "start_date": str(start_date),
        "end_date": str(end_date),
        "sharpe_ratio": avg_metrics.sharpe_ratio,
        "total_return": avg_metrics.total_return,
        "total_trades": avg_metrics.total_trades,
        "created_at": now,
        "response": response,
    }

    return response


def list_results() -> List[BacktestResultListItem]:
    """List all saved backtest results."""
    items = []
    for result_id, data in _backtest_results.items():
        items.append(
            BacktestResultListItem(
                result_id=result_id,
                factor_name=data["factor_name"],
                symbol=data["symbol"],
                start_date=data["start_date"],
                end_date=data["end_date"],
                sharpe_ratio=data["sharpe_ratio"],
                total_return=data["total_return"],
                total_trades=data["total_trades"],
                type=data["type"],
                created_at=data["created_at"],
            )
        )
    # Sort by creation time, newest first
    items.sort(key=lambda x: x.created_at, reverse=True)
    return items


def get_result(result_id: str) -> Optional[Any]:
    """Get a specific backtest result by ID."""
    data = _backtest_results.get(result_id)
    if data is None:
        return None
    return data["response"]


def delete_result(result_id: str) -> bool:
    """Delete a backtest result by ID."""
    if result_id in _backtest_results:
        del _backtest_results[result_id]
        return True
    return False


def clear_results() -> None:
    """Clear all backtest results (for testing)."""
    _backtest_results.clear()


async def run_monte_carlo(
    engine: Any,
    symbol: str,
    strategy: str = "momentum",
    num_simulations: int = 100,
    forecast_days: int = 30,
    initial_capital: float = 10000.0,
    config: Optional[Dict[str, Any]] = None,
) -> MonteCarloResponse:
    """
    Run a Monte Carlo simulation for a given strategy and symbol.

    Generates synthetic daily returns based on typical crypto volatility,
    then runs num_simulations independent random walks to estimate
    risk/reward distribution metrics.
    """
    np.random.seed(42)

    # Estimate daily return and volatility from typical crypto parameters
    daily_return = 0.001  # ~0.1% expected daily return
    daily_volatility = 0.025  # ~2.5% daily volatility (typical for crypto)

    # Run simulations
    final_values = np.zeros(num_simulations)
    all_paths = np.zeros((num_simulations, forecast_days))

    for sim in range(num_simulations):
        returns = np.random.normal(daily_return, daily_volatility, forecast_days)
        price_path = initial_capital * np.cumprod(1 + returns)
        all_paths[sim] = price_path
        final_values[sim] = price_path[-1]

    # Calculate metrics
    total_returns = (final_values - initial_capital) / initial_capital
    expected_return = float(np.mean(total_returns))
    expected_volatility = float(np.std(total_returns))
    sharpe_ratio = expected_return / expected_volatility if expected_volatility > 0 else 0.0

    # VaR and CVaR
    sorted_returns = np.sort(total_returns)
    var_95_idx = int(len(sorted_returns) * 0.05)
    var_99_idx = int(len(sorted_returns) * 0.01)
    var_95 = float(sorted_returns[var_95_idx]) if var_95_idx < len(sorted_returns) else 0.0
    var_99 = float(sorted_returns[var_99_idx]) if var_99_idx < len(sorted_returns) else 0.0
    cvar_95 = float(np.mean(sorted_returns[:var_95_idx])) if var_95_idx > 0 else 0.0

    max_return = float(np.max(total_returns))
    min_return = float(np.min(total_returns))
    profit_probability = float(np.mean(total_returns > 0))

    # Percentiles
    percentiles = {
        "p5": float(np.percentile(total_returns, 5)),
        "p10": float(np.percentile(total_returns, 10)),
        "p25": float(np.percentile(total_returns, 25)),
        "p50": float(np.percentile(total_returns, 50)),
        "p75": float(np.percentile(total_returns, 75)),
        "p90": float(np.percentile(total_returns, 90)),
        "p95": float(np.percentile(total_returns, 95)),
    }

    result_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()

    response = MonteCarloResponse(
        result_id=result_id,
        symbol=symbol,
        strategy=strategy,
        num_simulations=num_simulations,
        forecast_days=forecast_days,
        initial_capital=initial_capital,
        expected_return=expected_return,
        expected_volatility=expected_volatility,
        sharpe_ratio=sharpe_ratio,
        var_95=var_95,
        var_99=var_99,
        cvar_95=cvar_95,
        max_return=max_return,
        min_return=min_return,
        profit_probability=profit_probability,
        percentiles=percentiles,
        created_at=now,
    )

    # Store in memory
    _backtest_results[result_id] = {
        "type": "monte_carlo",
        "factor_name": strategy,
        "symbol": symbol,
        "start_date": "",
        "end_date": "",
        "sharpe_ratio": sharpe_ratio,
        "total_return": expected_return,
        "total_trades": num_simulations,
        "created_at": now,
        "response": response,
    }

    return response
