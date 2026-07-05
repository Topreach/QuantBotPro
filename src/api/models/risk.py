"""
Risk Models
===========
Pydantic models for risk management endpoints.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class RiskCheckItem(BaseModel):
    """Result of a single risk check."""
    passed: bool = Field(..., description="Whether the check passed")
    current: float = Field(..., description="Current value")
    limit: float = Field(..., description="Limit value")
    reason: Optional[str] = Field(None, description="Failure reason")
    severity: str = Field(..., description="Severity level")


class RiskCheckResponse(BaseModel):
    """Risk check results."""
    passed: bool = Field(..., description="Whether all checks passed")
    trading_halted: bool = Field(..., description="Whether trading is halted")
    halt_reason: Optional[str] = Field(None, description="Reason for halt")
    n_critical: int = Field(..., description="Number of critical failures")
    n_high: int = Field(..., description="Number of high failures")
    checks: Dict[str, RiskCheckItem] = Field(..., description="Individual check results")


class RiskLimitItem(BaseModel):
    """A single risk limit configuration."""
    name: str = Field(..., description="Limit name")
    current_value: float = Field(..., description="Current value")
    limit_value: float = Field(..., description="Configured limit")
    unit: str = Field(..., description="Unit of measurement")


class RiskLimitsResponse(BaseModel):
    """Current risk limit configurations."""
    limits: List[RiskLimitItem] = Field(..., description="Risk limits")
    trading_halted: bool = Field(..., description="Whether trading is halted")
    peak_equity: Optional[float] = Field(None, description="Peak equity recorded")


class BreachItem(BaseModel):
    """A single risk breach record."""
    time: float = Field(..., description="Breach timestamp")
    reason: str = Field(..., description="Breach reason")
    type: str = Field(..., description="Breach type")


class RiskStatusResponse(BaseModel):
    """Risk governor status."""
    trading_halted: bool = Field(..., description="Whether trading is halted")
    halt_reason: Optional[str] = Field(None, description="Halt reason")
    halt_time: Optional[float] = Field(None, description="Halt timestamp")
    peak_equity: Optional[float] = Field(None, description="Peak equity")
    n_breaches: int = Field(..., description="Number of breaches")
    recent_breaches: List[BreachItem] = Field(..., description="Recent breaches")
    # Enhanced analytics fields
    var_95: Optional[float] = Field(None, description="Value at Risk (95% confidence)")
    var_99: Optional[float] = Field(None, description="Value at Risk (99% confidence)")
    cvar_95: Optional[float] = Field(None, description="Conditional VaR (95% confidence)")
    cvar_99: Optional[float] = Field(None, description="Conditional VaR (99% confidence)")
    sharpe_ratio: Optional[float] = Field(None, description="Sharpe ratio")
    sortino_ratio: Optional[float] = Field(None, description="Sortino ratio")
    n_returns: int = Field(0, description="Number of return observations")
    n_snapshots: int = Field(0, description="Number of equity snapshots")


class UpdateRiskLimitRequest(BaseModel):
    """Request to update a risk limit."""
    limit_name: str = Field(..., description="Name of the limit to update")
    new_value: float = Field(..., description="New limit value")
    authorized_by: str = Field(..., description="Person authorizing the change")


class ReturnStatsItem(BaseModel):
    """Return distribution statistics."""
    count: int = Field(..., description="Number of observations")
    mean: float = Field(..., description="Mean return")
    std: float = Field(..., description="Standard deviation")
    min: float = Field(..., description="Minimum return")
    max: float = Field(..., description="Maximum return")
    skewness: float = Field(..., description="Skewness")
    kurtosis: float = Field(..., description="Kurtosis")


class CorrelationItem(BaseModel):
    """Correlation between two assets."""
    pair: str = Field(..., description="Asset pair name")
    value: float = Field(..., description="Correlation coefficient")


class RiskAnalyticsResponse(BaseModel):
    """Comprehensive risk analytics."""
    var_95: Optional[float] = Field(None, description="Value at Risk (95%)")
    var_99: Optional[float] = Field(None, description="Value at Risk (99%)")
    cvar_95: Optional[float] = Field(None, description="Conditional VaR (95%)")
    cvar_99: Optional[float] = Field(None, description="Conditional VaR (99%)")
    sharpe_ratio: Optional[float] = Field(None, description="Sharpe ratio")
    sortino_ratio: Optional[float] = Field(None, description="Sortino ratio")
    current_drawdown: float = Field(..., description="Current drawdown")
    return_stats: ReturnStatsItem = Field(..., description="Return statistics")
    trading_halted: bool = Field(..., description="Whether trading is halted")
    halt_reason: Optional[str] = Field(None, description="Halt reason")
    # Enhanced fields for frontend dashboard
    daily_risk_score: float = Field(0.5, description="Daily risk score (0-1, higher = riskier)")
    risk_level: str = Field("moderate", description="Risk level label")
    n_breaches: int = Field(0, description="Number of risk breaches")
    leverage_current: float = Field(0.0, description="Current leverage ratio")
    leverage_max: float = Field(3.0, description="Maximum allowed leverage")
    correlations: List[CorrelationItem] = Field(default_factory=list, description="Asset correlations")
