"""
Advanced risk engine for portfolio-level risk management.
Implements covariance estimation, risk parity, VaR/CVaR, and stress testing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
from scipy import stats as scipy_stats


class RiskModel(Enum):
    """Supported risk models."""
    HISTORICAL_COV = "historical_cov"
    EWMA_COV = "ewma_cov"
    SHRINKAGE_COV = "shrinkage_cov"
    DCC_GARCH = "dcc_garch"


class VaRMethod(Enum):
    """VaR calculation methods."""
    HISTORICAL = "historical"
    PARAMETRIC = "parametric"
    CORNISH_FISHER = "cornish_fisher"
    MONTE_CARLO = "monte_carlo"


@dataclass
class RiskMetrics:
    """Comprehensive portfolio risk metrics."""
    volatility: float
    var_95: float
    var_99: float
    cvar_95: float
    cvar_99: float
    beta: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    correlation_matrix: Optional[pd.DataFrame] = None
    component_var: Dict[str, float] = field(default_factory=dict)
    marginal_contributions: Dict[str, float] = field(default_factory=dict)


@dataclass
class StressTestResult:
    """Result of a stress test scenario."""
    scenario_name: str
    portfolio_loss: float
    var_impact: float
    worst_hit_asset: str
    worst_hit_loss: float
    diversification_benefit: float
    details: Dict[str, Any] = field(default_factory=dict)


class RiskEngine:
    """
    Advanced portfolio risk engine providing:
    - Covariance estimation (historical, EWMA, shrinkage)
    - Risk parity allocation
    - VaR/CVaR calculation
    - Component and marginal risk decomposition
    - Stress testing and scenario analysis
    - Risk budgeting
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._config = config or {}
        self._risk_model = RiskModel(self._config.get("risk_model", "ewma_cov"))
        self._var_method = VaRMethod(self._config.get("var_method", "historical"))
        self._lambda = self._config.get("ewma_lambda", 0.94)
        self._shrinkage_intensity = self._config.get("shrinkage_intensity", 0.5)
        self._confidence_levels = self._config.get("confidence_levels", [0.95, 0.99])

        # Return history
        self._return_history: Dict[str, np.ndarray] = {}
        self._covariance_matrix: Optional[np.ndarray] = None
        self._correlation_matrix: Optional[np.ndarray] = None
        self._mean_returns: Optional[np.ndarray] = None
        self._asset_names: List[str] = []

        # Stress scenarios
        self._stress_scenarios: Dict[str, Dict[str, float]] = {}

    def update_returns(
        self,
        returns: Dict[str, np.ndarray],
    ):
        """Update return history for all assets."""
        self._asset_names = list(returns.keys())
        self._return_history = returns

        # Align lengths
        min_len = min(len(v) for v in returns.values())
        self._return_history = {
            k: v[-min_len:] for k, v in returns.items()
        }

        # Update covariance
        self._compute_covariance()

    def compute_risk_metrics(
        self,
        weights: Optional[Dict[str, float]] = None,
    ) -> RiskMetrics:
        """Compute comprehensive risk metrics for a given portfolio."""
        if not self._return_history or not self._asset_names:
            return RiskMetrics(
                volatility=0.0, var_95=0.0, var_99=0.0,
                cvar_95=0.0, cvar_99=0.0, beta=0.0,
                sharpe_ratio=0.0, sortino_ratio=0.0, max_drawdown=0.0,
            )

        # Build weight vector
        if weights is None:
            w = np.ones(len(self._asset_names)) / len(self._asset_names)
        else:
            w = np.array([weights.get(name, 0.0) for name in self._asset_names])
            w = w / max(np.sum(w), 1e-10)

        # Portfolio returns
        returns_array = np.column_stack([
            self._return_history[name] for name in self._asset_names
        ])
        portfolio_returns = returns_array @ w

        # Volatility
        if self._covariance_matrix is not None:
            volatility = float(np.sqrt(w @ self._covariance_matrix @ w))
        else:
            volatility = float(np.std(portfolio_returns, ddof=1))

        # VaR and CVaR
        var_95, cvar_95 = self._compute_var_cvar(portfolio_returns, 0.95)
        var_99, cvar_99 = self._compute_var_cvar(portfolio_returns, 0.99)

        # Risk-free rate (assume 0 for crypto)
        rf = 0.0
        excess_returns = portfolio_returns - rf

        # Sharpe ratio
        sharpe = float(np.mean(excess_returns) / max(volatility, 1e-10)) * np.sqrt(365)

        # Sortino ratio
        downside = portfolio_returns[portfolio_returns < 0]
        downside_std = float(np.std(downside, ddof=1)) if len(downside) > 1 else volatility
        sortino = float(np.mean(excess_returns) / max(downside_std, 1e-10)) * np.sqrt(365)

        # Max drawdown
        cumulative = np.cumprod(1 + portfolio_returns)
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        max_dd = float(np.min(drawdown))

        # Beta (relative to equal-weighted portfolio)
        equal_weighted = np.mean(returns_array, axis=1)
        if np.std(equal_weighted) > 0:
            beta = float(np.cov(portfolio_returns, equal_weighted)[0, 1] /
                         np.var(equal_weighted))
        else:
            beta = 1.0

        # Component VaR
        component_var = self._compute_component_var(w, returns_array)

        # Marginal contributions
        marginal = self._compute_marginal_contributions(w)

        # Correlation matrix
        corr_df = None
        if self._correlation_matrix is not None:
            corr_df = pd.DataFrame(
                self._correlation_matrix,
                index=self._asset_names,
                columns=self._asset_names,
            )

        return RiskMetrics(
            volatility=volatility,
            var_95=var_95,
            var_99=var_99,
            cvar_95=cvar_95,
            cvar_99=cvar_99,
            beta=beta,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            max_drawdown=max_dd,
            correlation_matrix=corr_df,
            component_var=component_var,
            marginal_contributions=marginal,
        )

    def compute_risk_parity_weights(
        self,
        target_risk_contributions: Optional[Dict[str, float]] = None,
        max_iterations: int = 100,
        tolerance: float = 1e-6,
    ) -> Dict[str, float]:
        """
        Compute risk parity weights where each asset contributes equally to portfolio risk.
        Uses iterative optimization.
        """
        if self._covariance_matrix is None or not self._asset_names:
            return {name: 1.0 / len(self._asset_names) for name in self._asset_names}

        n = len(self._asset_names)
        cov = self._covariance_matrix

        # Target risk contributions
        if target_risk_contributions:
            target = np.array([
                target_risk_contributions.get(name, 1.0 / n)
                for name in self._asset_names
            ])
            target = target / np.sum(target)
        else:
            target = np.ones(n) / n

        # Initial guess: equal weights
        w = np.ones(n) / n

        for iteration in range(max_iterations):
            portfolio_var = w @ cov @ w
            portfolio_vol = np.sqrt(portfolio_var)

            # Marginal risk contributions
            marginal = cov @ w
            risk_contributions = w * marginal / max(portfolio_vol, 1e-10)

            # Check convergence
            if np.max(np.abs(risk_contributions - target)) < tolerance:
                break

            # Newton step
            for i in range(n):
                if risk_contributions[i] > 0 and w[i] > 0:
                    adjustment = (target[i] - risk_contributions[i]) / risk_contributions[i]
                    w[i] *= (1 + 0.5 * adjustment)

            # Normalize
            w = w / np.sum(w)
            w = np.maximum(w, 1e-6)
            w = w / np.sum(w)

        return {
            name: float(w[i])
            for i, name in enumerate(self._asset_names)
        }

    def run_stress_test(
        self,
        scenario: str,
        weights: Optional[Dict[str, float]] = None,
    ) -> StressTestResult:
        """
        Run a stress test scenario on the portfolio.
        Built-in scenarios: crash_2008, flash_crash, covid_march, crypto_winter
        """
        if not self._return_history or not self._asset_names:
            return StressTestResult(
                scenario_name=scenario, portfolio_loss=0.0,
                var_impact=0.0, worst_hit_asset="",
                worst_hit_loss=0.0, diversification_benefit=0.0,
            )

        # Get scenario shocks
        shocks = self._get_scenario_shocks(scenario)

        if weights is None:
            w = np.ones(len(self._asset_names)) / len(self._asset_names)
        else:
            w = np.array([weights.get(name, 0.0) for name in self._asset_names])
            w = w / max(np.sum(w), 1e-10)

        # Apply shocks
        asset_losses = {}
        for i, name in enumerate(self._asset_names):
            shock = shocks.get(name, -0.1)  # Default -10% shock
            asset_losses[name] = float(shock)

        portfolio_loss = float(np.sum(w * np.array(list(asset_losses.values()))))

        # VaR impact
        base_var, _ = self._compute_var_cvar(
            np.column_stack([self._return_history[n] for n in self._asset_names]) @ w,
            0.95,
        )
        stressed_var = base_var * (1 + abs(portfolio_loss))

        # Worst hit
        worst_asset = max(asset_losses.items(), key=lambda x: abs(x[1]))
        worst_hit_loss = float(w[list(asset_losses.keys()).index(worst_asset[0])] * worst_asset[1])

        # Diversification benefit
        equal_weight_loss = np.mean(list(asset_losses.values()))
        diversification_benefit = abs(equal_weight_loss - portfolio_loss)

        return StressTestResult(
            scenario_name=scenario,
            portfolio_loss=portfolio_loss,
            var_impact=stressed_var - base_var,
            worst_hit_asset=worst_asset[0],
            worst_hit_loss=worst_hit_loss,
            diversification_benefit=diversification_benefit,
            details={
                "asset_losses": asset_losses,
                "base_var_95": float(base_var),
                "stressed_var_95": float(stressed_var),
            },
        )

    def register_stress_scenario(
        self,
        name: str,
        shocks: Dict[str, float],
    ):
        """Register a custom stress test scenario."""
        self._stress_scenarios[name] = shocks

    def _compute_covariance(self):
        """Compute covariance matrix using selected model."""
        returns_array = np.column_stack([
            self._return_history[name] for name in self._asset_names
        ])

        # Handle single asset case (1D array from column_stack)
        if returns_array.ndim == 1:
            returns_array = returns_array.reshape(-1, 1)

        if self._risk_model == RiskModel.HISTORICAL_COV:
            self._covariance_matrix = np.cov(returns_array, rowvar=False)
        elif self._risk_model == RiskModel.EWMA_COV:
            self._covariance_matrix = self._compute_ewma_cov(returns_array)
        elif self._risk_model == RiskModel.SHRINKAGE_COV:
            self._covariance_matrix = self._compute_shrinkage_cov(returns_array)
        else:
            self._covariance_matrix = np.cov(returns_array, rowvar=False)

        # Ensure covariance matrix is 2D (single asset case can produce 0-d)
        if self._covariance_matrix.ndim == 0:
            self._covariance_matrix = np.atleast_2d(self._covariance_matrix)

        # Correlation matrix
        std = np.sqrt(np.diag(self._covariance_matrix))
        std_matrix = np.outer(std, std)
        self._correlation_matrix = self._covariance_matrix / max(np.max(std_matrix), 1e-10)

        # Mean returns
        self._mean_returns = np.mean(returns_array, axis=0)

    def _compute_ewma_cov(self, returns: np.ndarray) -> np.ndarray:
        """EWMA covariance with decay factor lambda."""
        n, m = returns.shape
        cov = np.zeros((m, m))
        decay_weights = np.array([(1 - self._lambda) * (self._lambda ** (n - 1 - i))
                                   for i in range(n)])
        decay_weights = decay_weights / np.sum(decay_weights)

        mean_returns = np.average(returns, axis=0, weights=decay_weights)
        centered = returns - mean_returns

        for i in range(m):
            for j in range(m):
                cov[i, j] = np.sum(decay_weights * centered[:, i] * centered[:, j])

        return cov

    def _compute_shrinkage_cov(self, returns: np.ndarray) -> np.ndarray:
        """Shrinkage covariance estimator (Ledoit-Wolf style)."""
        sample_cov = np.cov(returns, rowvar=False)
        n = returns.shape[0]

        # Target: diagonal, equal variance
        target = np.diag(np.diag(sample_cov))

        # Shrinkage intensity
        if self._shrinkage_intensity < 0:
            # Estimate optimal shrinkage
            self._shrinkage_intensity = self._estimate_shrinkage(returns, sample_cov)

        return (1 - self._shrinkage_intensity) * sample_cov + self._shrinkage_intensity * target

    def _estimate_shrinkage(self, returns: np.ndarray, sample_cov: np.ndarray) -> float:
        """Estimate optimal shrinkage intensity."""
        n, m = returns.shape
        if n < 2:
            return 0.5

        centered = returns - np.mean(returns, axis=0)
        var_sample = np.var(returns, axis=0, ddof=1)

        # Pi-estimator
        pi_sum = 0
        for i in range(m):
            for j in range(m):
                pi_sum += n * np.var(centered[:, i] * centered[:, j], ddof=1)

        gamma = np.sum((sample_cov - np.diag(var_sample)) ** 2)
        kappa = pi_sum / n

        shrinkage = max(0, min(1, (kappa - gamma) / (n * gamma + 1e-10)))
        return float(shrinkage)

    def _compute_var_cvar(
        self,
        returns: np.ndarray,
        confidence: float,
    ) -> Tuple[float, float]:
        """Compute VaR and CVaR at given confidence level."""
        if len(returns) < 10:
            return 0.0, 0.0

        if self._var_method == VaRMethod.HISTORICAL:
            var = float(np.percentile(returns, (1 - confidence) * 100))
            cvar = float(np.mean(returns[returns <= var])) if np.any(returns <= var) else var

        elif self._var_method == VaRMethod.PARAMETRIC:
            mean = np.mean(returns)
            std = np.std(returns, ddof=1)
            z = scipy_stats.norm.ppf(1 - confidence)
            var = float(mean + z * std)
            cvar = float(mean - std * scipy_stats.norm.pdf(z) / (1 - confidence))

        elif self._var_method == VaRMethod.CORNISH_FISHER:
            mean = np.mean(returns)
            std = np.std(returns, ddof=1)
            skew = scipy_stats.skew(returns)
            kurt = scipy_stats.kurtosis(returns, fisher=True)
            z = scipy_stats.norm.ppf(1 - confidence)
            z_cf = z + (z ** 2 - 1) * skew / 6 + (z ** 3 - 3 * z) * kurt / 24 - \
                   (2 * z ** 3 - 5 * z) * skew ** 2 / 36
            var = float(mean + z_cf * std)
            cvar = float(mean - std * scipy_stats.norm.pdf(z_cf) / (1 - confidence))

        else:  # Monte Carlo
            n_simulations = 10000
            mean = np.mean(returns)
            std = np.std(returns, ddof=1)
            simulated = np.random.normal(mean, std, n_simulations)
            var = float(np.percentile(simulated, (1 - confidence) * 100))
            cvar = float(np.mean(simulated[simulated <= var]))

        return var, cvar

    def _compute_component_var(
        self,
        weights: np.ndarray,
        returns: np.ndarray,
    ) -> Dict[str, float]:
        """Compute component VaR contribution for each asset."""
        if self._covariance_matrix is None:
            return {name: 0.0 for name in self._asset_names}

        portfolio_var = weights @ self._covariance_matrix @ weights
        portfolio_vol = np.sqrt(max(portfolio_var, 1e-10))

        # Marginal VaR
        marginal_var = (self._covariance_matrix @ weights) / portfolio_vol

        # Component VaR
        component_var = weights * marginal_var

        return {
            name: float(component_var[i])
            for i, name in enumerate(self._asset_names)
        }

    def _compute_marginal_contributions(self, weights: np.ndarray) -> Dict[str, float]:
        """Compute marginal risk contributions."""
        if self._covariance_matrix is None:
            return {name: 0.0 for name in self._asset_names}

        portfolio_var = weights @ self._covariance_matrix @ weights
        portfolio_vol = np.sqrt(max(portfolio_var, 1e-10))

        marginal = (self._covariance_matrix @ weights) / portfolio_vol

        return {
            name: float(marginal[i])
            for i, name in enumerate(self._asset_names)
        }

    def _get_scenario_shocks(self, scenario: str) -> Dict[str, float]:
        """Get asset shocks for a stress scenario."""
        # Check custom scenarios first
        if scenario in self._stress_scenarios:
            return self._stress_scenarios[scenario]

        # Built-in scenarios
        scenarios = {
            "crash_2008": {name: -0.40 for name in self._asset_names},
            "flash_crash": {name: -0.25 for name in self._asset_names},
            "covid_march": {name: -0.35 for name in self._asset_names},
            "crypto_winter": {name: -0.60 for name in self._asset_names},
            "liquidity_crisis": {name: -0.30 for name in self._asset_names},
            "rate_hike": {name: -0.15 for name in self._asset_names},
            "geopolitical_shock": {name: -0.20 for name in self._asset_names},
        }

        return scenarios.get(scenario, {name: -0.10 for name in self._asset_names})

    def get_status(self) -> Dict[str, Any]:
        """Get risk engine status."""
        return {
            "risk_model": self._risk_model.value,
            "var_method": self._var_method.value,
            "n_assets": len(self._asset_names),
            "covariance_estimated": self._covariance_matrix is not None,
            "n_scenarios": len(self._stress_scenarios),
            "ewma_lambda": self._lambda,
        }

    def reset(self):
        """Reset the risk engine state."""
        self._return_history.clear()
        self._covariance_matrix = None
        self._correlation_matrix = None
        self._mean_returns = None
        self._asset_names.clear()
        self._stress_scenarios.clear()
