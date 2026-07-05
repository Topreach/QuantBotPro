"""
Portfolio Health Score Service
==============================
Business logic layer connecting the portfolio health engine to the API.
"""

import logging
from typing import Any, Dict, List, Optional

from copilot.portfolio_health import PortfolioHealthScore, PortfolioHealthResult

logger = logging.getLogger(__name__)

# Singleton instance
_health_score: Optional[PortfolioHealthScore] = None


def get_health_score_engine() -> PortfolioHealthScore:
    """Get or create the health score engine singleton."""
    global _health_score
    if _health_score is None:
        _health_score = PortfolioHealthScore()
    return _health_score


def compute_health_score(
    portfolio_value: float,
    returns: Optional[List[float]] = None,
    positions: Optional[List[Dict[str, Any]]] = None,
    risk_metrics: Optional[Dict[str, Any]] = None,
    trade_history: Optional[List[Dict[str, Any]]] = None,
    monthly_returns: Optional[List[float]] = None,
) -> PortfolioHealthResult:
    """
    Compute comprehensive portfolio health score.

    Args:
        portfolio_value: Current portfolio value in USD
        returns: Historical daily returns
        positions: Current positions list
        risk_metrics: Current risk metrics dict
        trade_history: Historical trade records
        monthly_returns: Monthly return series

    Returns:
        PortfolioHealthResult with composite score and breakdown
    """
    engine = get_health_score_engine()
    return engine.compute(
        portfolio_value=portfolio_value,
        returns=returns,
        positions=positions,
        risk_metrics=risk_metrics,
        trade_history=trade_history,
        monthly_returns=monthly_returns,
    )


def get_health_score_status() -> Dict[str, Any]:
    """Get the status of the health score engine."""
    engine = get_health_score_engine()
    return engine.get_status()
