"""
Kelly Criterion Sizing
======================
Implements optimal position sizing using the Kelly Criterion and its variants.
Provides fractional Kelly, multi-asset Kelly, and regime-dependent sizing.

Features:
- Full Kelly for binary outcomes (win/loss)
- Gaussian Kelly for continuous returns
- Fractional Kelly for risk management
- Multi-asset Kelly portfolio optimization
- Regime-dependent Kelly factors
- Half-Kelly and other conservative variants
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import optimize as scipy_optimize
from scipy import stats

logger = logging.getLogger(__name__)


@dataclass
class KellyResult:
    """Result of Kelly sizing calculation."""
    optimal_fraction: float  # Fraction of capital to allocate (0-1)
    suggested_fraction: float  # After applying safety factor
    growth_rate: float  # Expected log growth rate
    probability_of_ruin: float  # Probability of losing 50% of capital
    half_life: float  # Time to double capital (in periods)
    confidence_interval: Tuple[float, float]  # 95% CI for optimal fraction
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "optimal_fraction": self.optimal_fraction,
            "suggested_fraction": self.suggested_fraction,
            "growth_rate": self.growth_rate,
            "probability_of_ruin": self.probability_of_ruin,
            "half_life": self.half_life,
            "confidence_interval": self.confidence_interval,
        }


class KellySizing:
    """
    Kelly Criterion position sizing with practical modifications.
    
    The Kelly Criterion maximizes the expected logarithm of wealth,
    which is asymptotically optimal. However, full Kelly can be
    volatile, so we provide fractional Kelly variants.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._config = config or {}
        
        # Safety factor (fraction of full Kelly to use)
        self._safety_factor = self._config.get("safety_factor", 0.25)  # 25% Kelly (conservative)
        
        # Maximum single position size
        self._max_position_pct = self._config.get("max_position_pct", 0.4)
        
        # Minimum edge required to take a trade
        self._min_edge = self._config.get("min_edge", 0.01)  # 1%
        
        # Regime-dependent Kelly multipliers
        self._regime_multipliers = self._config.get("regime_multipliers", {
            "bullish": 1.0,
            "neutral": 0.75,
            "bearish": 0.5,
            "crisis": 0.25,
        })

    def compute_binary_kelly(
        self, win_probability: float, win_loss_ratio: float
    ) -> KellyResult:
        """
        Compute Kelly fraction for binary outcomes (win/loss).
        
        f* = p - q/b
        where:
        - p = probability of winning
        - q = 1-p = probability of losing
        - b = win/loss ratio (e.g., 2 means you win twice what you risk)
        """
        if not 0 < win_probability < 1:
            raise ValueError("Win probability must be between 0 and 1")
        
        if win_loss_ratio <= 0:
            raise ValueError("Win/loss ratio must be positive")
        
        q = 1 - win_probability
        optimal_f = (win_probability * win_loss_ratio - q) / win_loss_ratio
        
        # Apply safety factor
        suggested_f = optimal_f * self._safety_factor
        
        # Apply max position constraint
        suggested_f = min(suggested_f, self._max_position_pct)
        
        # Only trade if there's sufficient edge
        if optimal_f < self._min_edge:
            suggested_f = 0.0
        
        # Expected growth rate
        if optimal_f > 0:
            growth = (
                win_probability * np.log(1 + optimal_f * win_loss_ratio) +
                q * np.log(1 - optimal_f)
            )
        else:
            growth = 0.0
        
        # Probability of ruin (losing 50% of capital)
        if optimal_f > 0:
            # For binary Kelly, ruin probability after n trials
            # P(ruin) ≈ exp(-2 * g * n / σ²) where g = growth rate
            # Simplified: P(losing 50%) = (q/p)^(0.5/f)
            if win_probability > 0.5:
                ruin_prob = (q / win_probability) ** (0.5 / optimal_f)
            else:
                ruin_prob = 1.0
        else:
            ruin_prob = 1.0
        
        # Half-life (time to double)
        if growth > 0:
            half_life = np.log(2) / growth
        else:
            half_life = float('inf')
        
        # Confidence interval (bootstrap estimate)
        n_simulations = 1000
        simulated_fs = []
        for _ in range(n_simulations):
            p_sim = win_probability + np.random.normal(0, 0.05)
            p_sim = np.clip(p_sim, 0.01, 0.99)
            f_sim = (p_sim * win_loss_ratio - (1 - p_sim)) / win_loss_ratio
            simulated_fs.append(f_sim)
        
        ci = (
            float(np.percentile(simulated_fs, 2.5)),
            float(np.percentile(simulated_fs, 97.5)),
        )
        
        return KellyResult(
            optimal_fraction=float(max(optimal_f, 0)),
            suggested_fraction=float(max(suggested_f, 0)),
            growth_rate=float(max(growth, 0)),
            probability_of_ruin=float(min(ruin_prob, 1)),
            half_life=float(half_life),
            confidence_interval=ci,
        )

    def compute_gaussian_kelly(
        self, expected_return: float, volatility: float, risk_free_rate: float = 0.05
    ) -> KellyResult:
        """
        Compute Kelly fraction for Gaussian (continuous) returns.
        
        f* = μ / σ²
        where:
        - μ = expected excess return
        - σ = standard deviation of returns
        """
        excess_return = expected_return - risk_free_rate
        
        if volatility <= 0:
            raise ValueError("Volatility must be positive")
        
        optimal_f = excess_return / (volatility ** 2)
        
        # Apply safety factor
        suggested_f = optimal_f * self._safety_factor
        
        # Apply max position constraint
        suggested_f = min(suggested_f, self._max_position_pct)
        
        # Only trade if there's sufficient edge
        if optimal_f < self._min_edge:
            suggested_f = 0.0
        
        # Expected growth rate: g = f*μ - 0.5*f²*σ²
        growth = optimal_f * excess_return - 0.5 * (optimal_f ** 2) * (volatility ** 2)
        
        # Probability of ruin (losing 50%)
        if optimal_f > 0:
            # For Gaussian: P(ruin) ≈ exp(-2 * g / σ²)
            ruin_prob = np.exp(-2 * growth / (volatility ** 2 + 1e-8))
        else:
            ruin_prob = 1.0
        
        # Half-life
        if growth > 0:
            half_life = np.log(2) / growth
        else:
            half_life = float('inf')
        
        # Confidence interval using standard error
        se = volatility / np.sqrt(252)  # Assuming daily data
        ci = (
            float(max(0, optimal_f - 1.96 * se)),
            float(optimal_f + 1.96 * se),
        )
        
        return KellyResult(
            optimal_fraction=float(max(optimal_f, 0)),
            suggested_fraction=float(max(suggested_f, 0)),
            growth_rate=float(max(growth, 0)),
            probability_of_ruin=float(min(ruin_prob, 1)),
            half_life=float(half_life),
            confidence_interval=ci,
        )

    def compute_multi_asset_kelly(
        self,
        expected_returns: np.ndarray,
        covariance_matrix: np.ndarray,
        risk_free_rate: float = 0.05,
    ) -> Dict[str, float]:
        """
        Compute multi-asset Kelly optimal portfolio.
        
        Maximizes: E[log(1 + w'r)] subject to sum(w) = 1
        Approximated by: max w'μ - 0.5*w'Σw
        """
        n_assets = len(expected_returns)
        excess_returns = expected_returns - risk_free_rate
        
        # Objective: maximize expected log growth
        def neg_growth(weights: np.ndarray) -> float:
            port_return = np.dot(weights, excess_returns)
            port_var = np.dot(weights, np.dot(covariance_matrix, weights))
            return -(port_return - 0.5 * port_var)
        
        # Constraints
        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        ]
        
        # Bounds (no short selling by default)
        bounds = [(0, self._max_position_pct) for _ in range(n_assets)]
        
        # Initial guess
        w0 = np.array([1.0 / n_assets] * n_assets)
        
        # Optimize
        result = scipy_optimize.minimize(
            neg_growth, w0, method="SLSQP",
            bounds=bounds, constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-12},
        )
        
        if not result.success:
            logger.warning(
                "Multi-asset Kelly optimization failed: %s", result.message
            )
            return {f"asset_{i}": 1.0 / n_assets for i in range(n_assets)}
        
        return {f"asset_{i}": float(w) for i, w in enumerate(result.x)}

    def apply_regime_multiplier(
        self, base_fraction: float, regime: str
    ) -> float:
        """Apply regime-dependent multiplier to Kelly fraction."""
        multiplier = self._regime_multipliers.get(regime.lower(), 0.5)
        adjusted = base_fraction * multiplier
        return float(min(adjusted, self._max_position_pct))

    def compute_optimal_fraction(
        self,
        expected_return: float,
        volatility: float,
        win_rate: Optional[float] = None,
        risk_free_rate: float = 0.05,
        regime: Optional[str] = None,
    ) -> KellyResult:
        """
        Compute optimal Kelly fraction using the best available method.
        Uses Gaussian Kelly by default, falls back to binary if win_rate provided.
        """
        if win_rate is not None:
            # Estimate win/loss ratio from expected return and volatility
            # Assuming returns are roughly Gaussian
            avg_win = expected_return + volatility * 0.5
            avg_loss = abs(expected_return - volatility * 0.5)
            win_loss_ratio = avg_win / (avg_loss + 1e-8)
            
            result = self.compute_binary_kelly(win_rate, win_loss_ratio)
        else:
            result = self.compute_gaussian_kelly(expected_return, volatility, risk_free_rate)
        
        # Apply regime multiplier
        if regime:
            result.suggested_fraction = self.apply_regime_multiplier(
                result.suggested_fraction, regime
            )
        
        return result

    def get_status(self) -> Dict[str, Any]:
        """Get sizing status."""
        return {
            "safety_factor": self._safety_factor,
            "max_position_pct": self._max_position_pct,
            "min_edge": self._min_edge,
            "regime_multipliers": self._regime_multipliers,
        }
