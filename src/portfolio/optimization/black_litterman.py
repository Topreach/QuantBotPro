"""
Black-Litterman Portfolio Optimizer
====================================
Implements the Black-Litterman model for portfolio optimization.
Combines market equilibrium returns with investor views to produce
stable, intuitive portfolio weights.

Key features:
- Market equilibrium (CAPM) prior estimation
- Investor views with confidence levels
- Posterior expected returns via Bayesian updating
- Mean-variance optimization on posterior
- View sensitivity analysis
- Tilt analysis relative to benchmark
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
class InvestorView:
    """An investor view on asset returns."""
    asset_names: List[str]  # Assets involved in this view
    view_type: str  # "absolute" or "relative"
    expected_return: float  # Expected return for absolute, spread for relative
    confidence: float  # 0 to 1 (1 = absolute certainty)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "asset_names": self.asset_names,
            "view_type": self.view_type,
            "expected_return": self.expected_return,
            "confidence": self.confidence,
        }


@dataclass
class BlackLittermanResult:
    """Result of Black-Litterman optimization."""
    weights: Dict[str, float]
    posterior_returns: Dict[str, float]
    posterior_covariance: Optional[pd.DataFrame]
    prior_returns: Dict[str, float]
    implied_risk_aversion: float
    portfolio_return: float
    portfolio_volatility: float
    portfolio_sharpe: float
    view_contributions: Dict[str, float]
    tilt: Dict[str, float]  # Weight difference from market cap weights
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "weights": self.weights,
            "posterior_returns": self.posterior_returns,
            "prior_returns": self.prior_returns,
            "implied_risk_aversion": self.implied_risk_aversion,
            "portfolio_return": self.portfolio_return,
            "portfolio_volatility": self.portfolio_volatility,
            "portfolio_sharpe": self.portfolio_sharpe,
            "view_contributions": self.view_contributions,
            "tilt": self.tilt,
        }


class BlackLittermanOptimizer:
    """
    Black-Litterman portfolio optimization model.
    
    The model works in two steps:
    1. Reverse-engineer market equilibrium returns from market cap weights
    2. Update with investor views to get posterior expected returns
    3. Run mean-variance optimization on posterior returns
    
    This produces more stable and intuitive portfolios than
    traditional mean-variance optimization.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._config = config or {}
        
        # Risk aversion parameter (lambda)
        self._risk_aversion = self._config.get("risk_aversion", 2.5)
        
        # Tau: uncertainty in the prior (scalar, typically 0.05-0.30)
        self._tau = self._config.get("tau", 0.05)
        
        # Delta: scaling factor for view uncertainty
        self._delta = self._config.get("delta", 1.0)
        
        # Optimization constraints
        self._min_weight = self._config.get("min_weight", 0.0)
        self._max_weight = self._config.get("max_weight", 0.4)
        self._leverage_limit = self._config.get("leverage_limit", 1.0)

    def optimize(
        self,
        market_cap_weights: Dict[str, float],
        covariance_matrix: pd.DataFrame,
        views: Optional[List[InvestorView]] = None,
        risk_free_rate: float = 0.05,
    ) -> BlackLittermanResult:
        """
        Run Black-Litterman optimization.
        
        Args:
            market_cap_weights: Market capitalization weights (benchmark)
            covariance_matrix: Asset return covariance matrix
            views: Optional list of investor views
            risk_free_rate: Annual risk-free rate
            
        Returns:
            BlackLittermanResult with optimized weights
        """
        assets = list(market_cap_weights.keys())
        n_assets = len(assets)
        
        # Validate inputs
        if n_assets < 2:
            raise ValueError("Need at least 2 assets for optimization")
        
        # Ensure covariance matrix matches assets
        cov = covariance_matrix.loc[assets, assets].values
        mc_weights = np.array([market_cap_weights[a] for a in assets])
        
        # Step 1: Compute implied equilibrium returns (reverse optimization)
        implied_returns = self._compute_implied_returns(mc_weights, cov)
        
        # Step 2: Incorporate views (if any)
        if views and len(views) > 0:
            posterior_returns, posterior_cov = self._incorporate_views(
                implied_returns, cov, views, assets
            )
        else:
            posterior_returns = implied_returns
            posterior_cov = cov
        
        # Step 3: Optimize portfolio on posterior
        weights = self._optimize_mean_variance(
            posterior_returns, posterior_cov, risk_free_rate
        )
        
        # Compute portfolio metrics
        port_return = float(np.dot(weights, posterior_returns))
        port_vol = float(np.sqrt(np.dot(weights, np.dot(posterior_cov, weights))))
        port_sharpe = float((port_return - risk_free_rate) / (port_vol + 1e-8))
        
        # View contributions
        view_contributions = {}
        if views:
            for i, view in enumerate(views):
                view_contributions[f"view_{i}"] = float(
                    np.dot(weights, posterior_returns - implied_returns)
                )
        
        # Tilt from market cap
        tilt = {
            assets[i]: float(weights[i] - mc_weights[i])
            for i in range(n_assets)
        }
        
        # Build result
        posterior_cov_df = pd.DataFrame(
            posterior_cov, index=assets, columns=assets
        ) if isinstance(posterior_cov, np.ndarray) else None
        
        return BlackLittermanResult(
            weights={assets[i]: float(weights[i]) for i in range(n_assets)},
            posterior_returns={assets[i]: float(posterior_returns[i]) for i in range(n_assets)},
            posterior_covariance=posterior_cov_df,
            prior_returns={assets[i]: float(implied_returns[i]) for i in range(n_assets)},
            implied_risk_aversion=self._risk_aversion,
            portfolio_return=port_return,
            portfolio_volatility=port_vol,
            portfolio_sharpe=port_sharpe,
            view_contributions=view_contributions,
            tilt=tilt,
        )

    def _compute_implied_returns(
        self, market_weights: np.ndarray, covariance: np.ndarray
    ) -> np.ndarray:
        """
        Reverse-engineer implied equilibrium returns.
        Π = λ * Σ * w_mkt
        
        Where:
        - Π: implied excess returns
        - λ: risk aversion coefficient
        - Σ: covariance matrix
        - w_mkt: market cap weights
        """
        implied = self._risk_aversion * covariance @ market_weights
        return implied

    def _incorporate_views(
        self,
        prior_returns: np.ndarray,
        covariance: np.ndarray,
        views: List[InvestorView],
        assets: List[str],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Incorporate investor views using Bayesian updating.
        
        Posterior ~ N(Π_post, Σ_post)
        where:
        Π_post = [(τΣ)⁻¹ + P'Ω⁻¹P]⁻¹ * [(τΣ)⁻¹Π + P'Ω⁻¹Q]
        Σ_post = Σ + [(τΣ)⁻¹ + P'Ω⁻¹P]⁻¹
        """
        n_assets = len(assets)
        n_views = len(views)
        
        # Build pick matrix P (k x n) and view vector Q (k x 1)
        P = np.zeros((n_views, n_assets))
        Q = np.zeros(n_views)
        Omega = np.zeros((n_views, n_views))  # View uncertainty matrix
        
        for i, view in enumerate(views):
            for j, asset_name in enumerate(view.asset_names):
                if asset_name in assets:
                    idx = assets.index(asset_name)
                    if view.view_type == "absolute":
                        P[i, idx] = 1.0 / len(view.asset_names)
                    elif view.view_type == "relative":
                        if j == 0:
                            P[i, idx] = 1.0
                        else:
                            P[i, idx] = -1.0 / (len(view.asset_names) - 1)
            
            Q[i] = view.expected_return
            
            # View uncertainty: lower confidence = higher uncertainty
            view_uncertainty = self._delta * (1 - view.confidence) / (view.confidence + 1e-8)
            Omega[i, i] = view_uncertainty
        
        # Bayesian update
        tau_sigma = self._tau * covariance
        
        # Posterior precision
        try:
            tau_sigma_inv = np.linalg.inv(tau_sigma)
        except np.linalg.LinAlgError:
            tau_sigma_inv = np.linalg.pinv(tau_sigma)
        
        try:
            omega_inv = np.linalg.inv(Omega)
        except np.linalg.LinAlgError:
            omega_inv = np.linalg.pinv(Omega)
        
        # Posterior mean
        M_inv = np.linalg.inv(tau_sigma_inv + P.T @ omega_inv @ P)
        posterior_mean = M_inv @ (tau_sigma_inv @ prior_returns + P.T @ omega_inv @ Q)
        
        # Posterior covariance
        posterior_cov = covariance + M_inv
        
        return posterior_mean, posterior_cov

    def _optimize_mean_variance(
        self,
        expected_returns: np.ndarray,
        covariance: np.ndarray,
        risk_free_rate: float,
    ) -> np.ndarray:
        """
        Mean-variance optimization to maximize Sharpe ratio.
        """
        n_assets = len(expected_returns)
        
        # Objective: minimize negative Sharpe ratio
        def neg_sharpe(weights: np.ndarray) -> float:
            port_return = np.dot(weights, expected_returns)
            port_vol = np.sqrt(np.dot(weights, np.dot(covariance, weights)))
            sharpe = (port_return - risk_free_rate) / (port_vol + 1e-8)
            return -sharpe
        
        # Constraints
        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - self._leverage_limit},
        ]
        
        # Bounds
        bounds = [(self._min_weight, self._max_weight) for _ in range(n_assets)]
        
        # Initial guess: equal weight
        w0 = np.array([1.0 / n_assets] * n_assets)
        
        # Optimize
        result = scipy_optimize.minimize(
            neg_sharpe, w0, method="SLSQP",
            bounds=bounds, constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-12},
        )
        
        if not result.success:
            logger.warning(
                "Optimization did not converge: %s. Using fallback weights.",
                result.message,
            )
            # Fallback to equal weight
            return np.array([1.0 / n_assets] * n_assets)
        
        return result.x

    def compute_view_sensitivity(
        self,
        market_cap_weights: Dict[str, float],
        covariance_matrix: pd.DataFrame,
        base_views: List[InvestorView],
    ) -> pd.DataFrame:
        """
        Compute how sensitive the optimal weights are to each view.
        Tests by removing each view and measuring weight changes.
        """
        base_result = self.optimize(market_cap_weights, covariance_matrix, base_views)
        base_weights = base_result.weights
        
        sensitivities = {}
        for i in range(len(base_views)):
            reduced_views = base_views[:i] + base_views[i+1:]
            if reduced_views:
                result = self.optimize(market_cap_weights, covariance_matrix, reduced_views)
            else:
                result = self.optimize(market_cap_weights, covariance_matrix)
            
            weight_changes = {
                asset: abs(base_weights[asset] - result.weights.get(asset, 0))
                for asset in base_weights
            }
            sensitivities[f"view_{i}"] = weight_changes
        
        return pd.DataFrame(sensitivities)

    def get_status(self) -> Dict[str, Any]:
        """Get optimizer status."""
        return {
            "risk_aversion": self._risk_aversion,
            "tau": self._tau,
            "delta": self._delta,
            "min_weight": self._min_weight,
            "max_weight": self._max_weight,
            "leverage_limit": self._leverage_limit,
        }
