"""
Modern Portfolio Theory (MPT) Optimizer
========================================
Classical mean-variance portfolio optimization with practical extensions.
Provides efficient frontier computation, maximum Sharpe, minimum variance,
and risk parity portfolios.

Features:
- Efficient frontier computation
- Maximum Sharpe ratio portfolio
- Minimum variance portfolio
- Maximum diversification portfolio
- Risk parity portfolio
- Target return optimization
- Portfolio constraints (long-only, bounds, sector limits)
- Efficient frontier visualization data
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import optimize as scipy_optimize

logger = logging.getLogger(__name__)


@dataclass
class MPTOptimizationResult:
    """Result of MPT optimization."""
    weights: Dict[str, float]
    expected_return: float
    expected_volatility: float
    sharpe_ratio: float
    diversification_ratio: float
    optimization_method: str  # "max_sharpe", "min_vol", "risk_parity", "target_return"
    efficient_frontier: Optional[List[Dict[str, float]]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "weights": self.weights,
            "expected_return": self.expected_return,
            "expected_volatility": self.expected_volatility,
            "sharpe_ratio": self.sharpe_ratio,
            "diversification_ratio": self.diversification_ratio,
            "optimization_method": self.optimization_method,
        }


class MPTOptimizer:
    """
    Modern Portfolio Theory optimizer with multiple optimization objectives.
    
    Supports:
    - Maximum Sharpe ratio (tangency portfolio)
    - Minimum volatility
    - Risk parity (equal risk contribution)
    - Maximum diversification
    - Target return optimization
    - Efficient frontier computation
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._config = config or {}
        
        # Default constraints
        self._min_weight = self._config.get("min_weight", 0.0)
        self._max_weight = self._config.get("max_weight", 0.4)
        self._leverage_limit = self._config.get("leverage_limit", 1.0)
        
        # Efficient frontier
        self._frontier_points = self._config.get("frontier_points", 50)

    def max_sharpe(
        self,
        expected_returns: np.ndarray,
        covariance: np.ndarray,
        risk_free_rate: float = 0.05,
        assets: Optional[List[str]] = None,
    ) -> MPTOptimizationResult:
        """Maximize Sharpe ratio (tangency portfolio)."""
        n = len(expected_returns)
        
        def neg_sharpe(weights: np.ndarray) -> float:
            port_return = np.dot(weights, expected_returns)
            port_vol = np.sqrt(np.dot(weights, np.dot(covariance, weights)))
            sharpe = (port_return - risk_free_rate) / (port_vol + 1e-8)
            return -sharpe
        
        weights = self._optimize(neg_sharpe, n)
        return self._build_result(weights, expected_returns, covariance, risk_free_rate, "max_sharpe")

    def min_volatility(
        self,
        expected_returns: np.ndarray,
        covariance: np.ndarray,
        risk_free_rate: float = 0.05,
        assets: Optional[List[str]] = None,
    ) -> MPTOptimizationResult:
        """Minimize portfolio volatility."""
        n = len(expected_returns)
        
        def portfolio_vol(weights: np.ndarray) -> float:
            return float(np.sqrt(np.dot(weights, np.dot(covariance, weights))))
        
        weights = self._optimize(portfolio_vol, n)
        return self._build_result(weights, expected_returns, covariance, risk_free_rate, "min_vol")

    def risk_parity(
        self,
        expected_returns: np.ndarray,
        covariance: np.ndarray,
        risk_free_rate: float = 0.05,
        assets: Optional[List[str]] = None,
    ) -> MPTOptimizationResult:
        """
        Risk parity portfolio (equal risk contribution).
        Each asset contributes equally to portfolio risk.
        """
        n = len(expected_returns)
        
        def risk_parity_objective(weights: np.ndarray) -> float:
            port_var = np.dot(weights, np.dot(covariance, weights))
            port_vol = np.sqrt(port_var)
            
            # Marginal risk contributions
            marginal = covariance @ weights
            risk_contributions = weights * marginal / (port_vol + 1e-8)
            
            # Target: equal risk contribution
            target = 1.0 / n
            error = np.sum((risk_contributions - target) ** 2)
            return error
        
        weights = self._optimize(risk_parity_objective, n)
        return self._build_result(weights, expected_returns, covariance, risk_free_rate, "risk_parity")

    def max_diversification(
        self,
        expected_returns: np.ndarray,
        covariance: np.ndarray,
        risk_free_rate: float = 0.05,
        assets: Optional[List[str]] = None,
    ) -> MPTOptimizationResult:
        """Maximize diversification ratio."""
        n = len(expected_returns)
        asset_vols = np.sqrt(np.diag(covariance))
        
        def neg_div_ratio(weights: np.ndarray) -> float:
            weighted_vol = np.dot(weights, asset_vols)
            port_vol = np.sqrt(np.dot(weights, np.dot(covariance, weights)))
            div_ratio = weighted_vol / (port_vol + 1e-8)
            return -div_ratio
        
        weights = self._optimize(neg_div_ratio, n)
        return self._build_result(weights, expected_returns, covariance, risk_free_rate, "max_diversification")

    def target_return(
        self,
        expected_returns: np.ndarray,
        covariance: np.ndarray,
        target: float,
        risk_free_rate: float = 0.05,
        assets: Optional[List[str]] = None,
    ) -> MPTOptimizationResult:
        """Minimize volatility for a target return."""
        n = len(expected_returns)
        
        def portfolio_vol(weights: np.ndarray) -> float:
            return float(np.sqrt(np.dot(weights, np.dot(covariance, weights))))
        
        # Add target return constraint
        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - self._leverage_limit},
            {"type": "eq", "fun": lambda w: np.dot(w, expected_returns) - target},
        ]
        
        bounds = [(self._min_weight, self._max_weight) for _ in range(n)]
        w0 = np.array([1.0 / n] * n)
        
        result = scipy_optimize.minimize(
            portfolio_vol, w0, method="SLSQP",
            bounds=bounds, constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-12},
        )
        
        if not result.success:
            logger.warning(
                "Target return optimization failed: %s", result.message
            )
            return self.min_volatility(expected_returns, covariance, risk_free_rate, assets)
        
        return self._build_result(
            result.x, expected_returns, covariance, risk_free_rate, "target_return"
        )

    def compute_efficient_frontier(
        self,
        expected_returns: np.ndarray,
        covariance: np.ndarray,
        risk_free_rate: float = 0.05,
    ) -> List[Dict[str, float]]:
        """Compute the efficient frontier."""
        n = len(expected_returns)
        
        # Get min and max return portfolios
        min_vol_result = self.min_volatility(expected_returns, covariance, risk_free_rate)
        max_ret_idx = np.argmax(expected_returns)
        
        max_return = expected_returns[max_ret_idx]
        min_return = min_vol_result.expected_return
        
        if max_return <= min_return:
            return []
        
        # Generate target returns
        target_returns = np.linspace(min_return, max_return, self._frontier_points)
        
        frontier = []
        for target in target_returns:
            try:
                result = self.target_return(expected_returns, covariance, target, risk_free_rate)
                frontier.append({
                    "volatility": result.expected_volatility,
                    "return": result.expected_return,
                    "sharpe": result.sharpe_ratio,
                })
            except Exception:
                continue
        
        return frontier

    def _optimize(
        self, objective_fn, n_assets: int
    ) -> np.ndarray:
        """Run constrained optimization."""
        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - self._leverage_limit},
        ]
        
        bounds = [(self._min_weight, self._max_weight) for _ in range(n_assets)]
        w0 = np.array([1.0 / n_assets] * n_assets)
        
        result = scipy_optimize.minimize(
            objective_fn, w0, method="SLSQP",
            bounds=bounds, constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-12},
        )
        
        if not result.success:
            logger.warning(
                "Optimization failed: %s. Using equal weights.", result.message
            )
            return np.array([1.0 / n_assets] * n_assets)
        
        return result.x

    def _build_result(
        self,
        weights: np.ndarray,
        expected_returns: np.ndarray,
        covariance: np.ndarray,
        risk_free_rate: float,
        method: str,
        assets: Optional[List[str]] = None,
    ) -> MPTOptimizationResult:
        """Build optimization result from weights."""
        port_return = float(np.dot(weights, expected_returns))
        port_vol = float(np.sqrt(np.dot(weights, np.dot(covariance, weights))))
        sharpe = float((port_return - risk_free_rate) / (port_vol + 1e-8))
        
        # Diversification ratio
        asset_vols = np.sqrt(np.diag(covariance))
        weighted_vol = float(np.dot(weights, asset_vols))
        div_ratio = float(weighted_vol / (port_vol + 1e-8))
        
        # Build weight dict
        if assets:
            weight_dict = {assets[i]: float(weights[i]) for i in range(len(assets))}
        else:
            weight_dict = {f"asset_{i}": float(weights[i]) for i in range(len(weights))}
        
        return MPTOptimizationResult(
            weights=weight_dict,
            expected_return=port_return,
            expected_volatility=port_vol,
            sharpe_ratio=sharpe,
            diversification_ratio=div_ratio,
            optimization_method=method,
        )

    def get_status(self) -> Dict[str, Any]:
        """Get optimizer status."""
        return {
            "min_weight": self._min_weight,
            "max_weight": self._max_weight,
            "leverage_limit": self._leverage_limit,
            "frontier_points": self._frontier_points,
        }
