"""
Backtest Models
===============
Pydantic models for backtesting request/response validation.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class BacktestConfig(BaseModel):
    """Optional configuration overrides for a backtest run."""
    transaction_cost_pct: Optional[float] = Field(None, ge=0.0, le=0.1)
    slippage_pct: Optional[float] = Field(None, ge=0.0, le=0.1)
    min_trades: Optional[int] = Field(None, ge=1)


class BacktestRunRequest(BaseModel):
    """Request to run a single-factor backtest."""
    factor_name: str = Field(..., min_length=1, max_length=128)
    symbol: str = Field(..., min_length=1, max_length=32)
    start_date: str = Field(..., description="Start date in YYYY-MM-DD format")
    end_date: str = Field(..., description="End date in YYYY-MM-DD format")
    config: Optional[BacktestConfig] = None


class WalkForwardRequest(BaseModel):
    """Request to run a walk-forward backtest."""
    factor_name: str = Field(..., min_length=1, max_length=128)
    symbol: str = Field(..., min_length=1, max_length=32)
    start_date: str = Field(..., description="Start date in YYYY-MM-DD format")
    end_date: str = Field(..., description="End date in YYYY-MM-DD format")
    n_splits: int = Field(4, ge=2, le=20)
    config: Optional[BacktestConfig] = None


class PerformanceMetricsResponse(BaseModel):
    """Performance metrics returned from a backtest."""
    total_return: float = 0.0
    annualized_return: float = 0.0
    annualized_volatility: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    max_drawdown: float = 0.0
    max_drawdown_duration: int = 0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    total_trades: int = 0
    avg_holding_period: float = 0.0
    avg_trade_return: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    best_trade: float = 0.0
    worst_trade: float = 0.0
    information_coefficient: float = 0.0
    ic_std: float = 0.0
    ic_ratio: float = 0.0
    factor_turnover: float = 0.0
    factor_decay_rate: float = 0.0
    var_95: float = 0.0
    cvar_95: float = 0.0
    skewness: float = 0.0
    kurtosis: float = 0.0


class BacktestRunResponse(BaseModel):
    """Response from a single backtest run."""
    result_id: str = Field(..., description="Unique identifier for this result")
    factor_name: str
    symbol: str
    start_date: str
    end_date: str
    metrics: PerformanceMetricsResponse
    equity_curve: List[float] = Field(default_factory=list)
    drawdown_curve: List[float] = Field(default_factory=list)
    monthly_returns: List[float] = Field(default_factory=list)
    regime_performance: Dict[str, PerformanceMetricsResponse] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: str = ""


class WalkForwardSplit(BaseModel):
    """Metrics for a single walk-forward split."""
    split_index: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    ic_direction: float
    metrics: PerformanceMetricsResponse


class WalkForwardResponse(BaseModel):
    """Response from a walk-forward backtest."""
    result_id: str
    factor_name: str
    symbol: str
    start_date: str
    end_date: str
    n_splits: int
    splits: List[WalkForwardSplit] = Field(default_factory=list)
    average_metrics: PerformanceMetricsResponse
    consistency_score: float = 0.0
    created_at: str = ""


class BacktestResultListItem(BaseModel):
    """Summary item for listing saved backtest results."""
    result_id: str
    factor_name: str
    symbol: str
    start_date: str
    end_date: str
    sharpe_ratio: float = 0.0
    total_return: float = 0.0
    total_trades: int = 0
    type: str = "standard"  # "standard" or "walk_forward"
    created_at: str = ""


class BacktestListResponse(BaseModel):
    """Response listing all saved backtest results."""
    results: List[BacktestResultListItem] = Field(default_factory=list)
    total: int = 0


class MonteCarloRequest(BaseModel):
    """Request to run a Monte Carlo simulation."""
    symbol: str = Field(..., min_length=1, max_length=32)
    strategy: str = Field("momentum", description="Strategy name to simulate")
    num_simulations: int = Field(100, ge=10, le=10000)
    forecast_days: int = Field(30, ge=1, le=365)
    initial_capital: float = Field(10000.0, ge=100)
    config: Optional[BacktestConfig] = None


class MonteCarloResponse(BaseModel):
    """Response from a Monte Carlo simulation."""
    result_id: str
    symbol: str
    strategy: str
    num_simulations: int
    forecast_days: int
    initial_capital: float
    expected_return: float = 0.0
    expected_volatility: float = 0.0
    sharpe_ratio: float = 0.0
    var_95: float = 0.0
    var_99: float = 0.0
    cvar_95: float = 0.0
    max_return: float = 0.0
    min_return: float = 0.0
    profit_probability: float = 0.0
    percentiles: Dict[str, float] = Field(default_factory=dict)
    created_at: str = ""


class BacktestDeleteResponse(BaseModel):
    """Response from deleting a backtest result."""
    success: bool
    message: str
