"""
Risk Service
============
Wraps RiskGovernor for API consumption.
"""

import logging
from typing import Any, Dict, List, Optional

from api.models.risk import (
    BreachItem,
    ReturnStatsItem,
    RiskAnalyticsResponse,
    RiskCheckItem,
    RiskCheckResponse,
    RiskLimitItem,
    RiskLimitsResponse,
    RiskStatusResponse,
    UpdateRiskLimitRequest,
)
from api.middleware import NotFoundException

logger = logging.getLogger(__name__)


def run_risk_check(
    risk_governor: Any,
    current_equity: float,
    current_exposure: float,
    positions: Optional[Dict[str, Dict[str, Any]]] = None,
) -> RiskCheckResponse:
    """
    Run all risk checks.

    Args:
        risk_governor: RiskGovernor instance
        current_equity: Current portfolio equity
        current_exposure: Current total exposure
        positions: Current positions dict (optional)

    Returns:
        RiskCheckResponse model
    """
    result = risk_governor.check(current_equity, current_exposure, positions)

    checks = {}
    for name, check in result.get("checks", {}).items():
        checks[name] = RiskCheckItem(
            passed=check.get("passed", True),
            current=check.get("current", 0.0),
            limit=check.get("limit", 0.0),
            reason=check.get("reason"),
            severity=check.get("severity", "INFO"),
        )

    return RiskCheckResponse(
        passed=result.get("passed", True),
        trading_halted=result.get("trading_halted", False),
        halt_reason=result.get("halt_reason"),
        n_critical=result.get("n_critical", 0),
        n_high=result.get("n_high", 0),
        checks=checks,
    )


def get_risk_limits(risk_governor: Any) -> RiskLimitsResponse:
    """
    Get current risk limit configurations with actual current values.

    Args:
        risk_governor: RiskGovernor instance

    Returns:
        RiskLimitsResponse model
    """
    # Compute actual current drawdown from peak equity
    current_drawdown = 0.0
    if risk_governor.peak_equity is not None and risk_governor.peak_equity > 0:
        if risk_governor.equity_snapshots:
            current_equity = risk_governor.equity_snapshots[-1].get("equity", risk_governor.peak_equity)
        else:
            current_equity = risk_governor.peak_equity
        current_drawdown = (risk_governor.peak_equity - current_equity) / risk_governor.peak_equity

    # Compute actual daily loss
    daily_loss = 0.0
    if risk_governor.daily_start_equity is not None and risk_governor.daily_start_equity > 0:
        if risk_governor.equity_snapshots:
            current_equity = risk_governor.equity_snapshots[-1].get("equity", risk_governor.daily_start_equity)
            daily_loss = (risk_governor.daily_start_equity - current_equity) / risk_governor.daily_start_equity

    # Compute actual weekly loss
    weekly_loss = 0.0
    if risk_governor.weekly_start_equity is not None and risk_governor.weekly_start_equity > 0:
        if risk_governor.equity_snapshots:
            current_equity = risk_governor.equity_snapshots[-1].get("equity", risk_governor.weekly_start_equity)
            weekly_loss = (risk_governor.weekly_start_equity - current_equity) / risk_governor.weekly_start_equity

    # Compute actual exposure and leverage from latest snapshot
    current_exposure = 0.0
    current_leverage = 0.0
    if risk_governor.equity_snapshots:
        latest = risk_governor.equity_snapshots[-1]
        current_exposure = latest.get("exposure", 0.0)
        equity = latest.get("equity", 1.0)
        if equity > 0:
            current_leverage = current_exposure / equity

    limits = [
        RiskLimitItem(
            name="max_drawdown",
            current_value=current_drawdown,
            limit_value=risk_governor.max_drawdown,
            unit="ratio",
        ),
        RiskLimitItem(
            name="daily_loss_limit",
            current_value=daily_loss,
            limit_value=risk_governor.daily_loss_limit,
            unit="ratio",
        ),
        RiskLimitItem(
            name="weekly_loss_limit",
            current_value=weekly_loss,
            limit_value=risk_governor.weekly_loss_limit,
            unit="ratio",
        ),
        RiskLimitItem(
            name="max_exposure",
            current_value=current_exposure,
            limit_value=risk_governor.max_exposure,
            unit="ratio",
        ),
        RiskLimitItem(
            name="max_position_pct",
            current_value=risk_governor.max_position_pct,
            limit_value=risk_governor.max_position_pct,
            unit="ratio",
        ),
        RiskLimitItem(
            name="max_leverage",
            current_value=current_leverage,
            limit_value=risk_governor.max_leverage,
            unit="x",
        ),
    ]

    return RiskLimitsResponse(
        limits=limits,
        trading_halted=risk_governor.trading_halted,
        peak_equity=risk_governor.peak_equity,
    )


def get_risk_status(risk_governor: Any) -> RiskStatusResponse:
    """
    Get risk governor status.

    Args:
        risk_governor: RiskGovernor instance

    Returns:
        RiskStatusResponse model
    """
    status = risk_governor.get_status()

    breaches = [
        BreachItem(
            time=b.get("time", 0),
            reason=b.get("reason", ""),
            type=b.get("type", ""),
        )
        for b in status.get("recent_breaches", [])
    ]

    return RiskStatusResponse(
        trading_halted=status.get("trading_halted", False),
        halt_reason=status.get("halt_reason"),
        halt_time=status.get("halt_time"),
        peak_equity=status.get("peak_equity"),
        n_breaches=status.get("n_breaches", 0),
        recent_breaches=breaches,
    )


def update_risk_limit(
    risk_governor: Any,
    limit_name: str,
    new_value: float,
) -> RiskLimitItem:
    """
    Update a risk limit value.

    Args:
        risk_governor: RiskGovernor instance
        limit_name: Name of the limit to update
        new_value: New limit value

    Returns:
        Updated RiskLimitItem

    Raises:
        NotFoundException: If limit name is unknown
    """
    valid_limits = {
        "max_drawdown": "max_drawdown",
        "daily_loss_limit": "daily_loss_limit",
        "weekly_loss_limit": "weekly_loss_limit",
        "max_exposure": "max_exposure",
        "max_position_pct": "max_position_pct",
        "max_leverage": "max_leverage",
    }

    if limit_name not in valid_limits:
        raise NotFoundException(f"Unknown risk limit: {limit_name}")

    setattr(risk_governor, limit_name, new_value)
    logger.warning(f"Risk limit {limit_name} updated to {new_value}")

    return RiskLimitItem(
        name=limit_name,
        current_value=new_value,
        limit_value=new_value,
        unit="ratio",
    )


def get_risk_analytics(risk_governor: Any) -> RiskAnalyticsResponse:
    """
    Get comprehensive risk analytics including VaR, CVaR, Sharpe ratio.

    Args:
        risk_governor: RiskGovernor instance

    Returns:
        RiskAnalyticsResponse model
    """
    analytics = risk_governor.get_analytics()

    return_stats = analytics.get("return_stats", {})
    return_stats_item = ReturnStatsItem(
        count=return_stats.get("count", 0),
        mean=return_stats.get("mean", 0.0),
        std=return_stats.get("std", 0.0),
        min=return_stats.get("min", 0.0),
        max=return_stats.get("max", 0.0),
        skewness=return_stats.get("skewness", 0.0),
        kurtosis=return_stats.get("kurtosis", 0.0),
    )

    # Build correlation items
    from api.models.risk import CorrelationItem
    raw_correlations = analytics.get("correlations", [])
    correlations = [
        CorrelationItem(pair=c.get("pair", ""), value=c.get("value", 0.0))
        for c in raw_correlations
    ]

    return RiskAnalyticsResponse(
        var_95=analytics.get("var_95"),
        var_99=analytics.get("var_99"),
        cvar_95=analytics.get("cvar_95"),
        cvar_99=analytics.get("cvar_99"),
        sharpe_ratio=analytics.get("sharpe_ratio"),
        sortino_ratio=analytics.get("sortino_ratio"),
        current_drawdown=analytics.get("current_drawdown", 0.0),
        return_stats=return_stats_item,
        trading_halted=risk_governor.trading_halted,
        halt_reason=risk_governor.halt_reason,
        # Enhanced fields
        daily_risk_score=analytics.get("daily_risk_score", 0.5),
        risk_level=analytics.get("risk_level", "moderate"),
        n_breaches=analytics.get("n_breaches", 0),
        leverage_current=analytics.get("leverage_current", 0.0),
        leverage_max=analytics.get("leverage_max", 3.0),
        correlations=correlations,
    )
