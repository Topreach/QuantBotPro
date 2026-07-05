"""
Adaptive AI Controller: Dynamically tunes system parameters based on
recent performance, market regime, and prediction accuracy.

This controller acts as the "meta-optimizer" for the entire trading system,
adjusting parameters like:
- Minimum confidence thresholds for trade execution
- Strategy allocation aggressiveness
- Risk governor limits (drawdown, exposure)
- Retraining frequency
- Slippage model parameters
- Ensemble weight adaptation rate
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class AdaptiveControllerConfig:
    """Configuration for the AdaptiveController."""

    window_size: int = 50
    """Number of recent predictions to evaluate."""

    min_samples: int = 20
    """Minimum samples before adjustments begin."""

    adjustment_rate: float = 0.05
    """How aggressively to adjust parameters (0-1)."""

    max_adjustment: float = 0.3
    """Maximum single adjustment magnitude."""

    cooldown_periods: int = 10
    """Number of ticks between adjustments."""

    accuracy_target: float = 0.55
    """Target accuracy to tune towards."""

    sharpe_target: float = 1.5
    """Target Sharpe ratio to tune towards."""


class AdaptiveController:
    """Dynamically tunes system parameters based on recent performance.

    The controller monitors prediction accuracy, Sharpe ratio, drawdown,
    and market volatility to adjust parameters across the system.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self._config = AdaptiveControllerConfig(**(config or {}))

        # Performance tracking
        self._accuracy_history: deque = deque(maxlen=self._config.window_size)
        self._sharpe_history: deque = deque(maxlen=self._config.window_size)
        self._volatility_history: deque = deque(maxlen=self._config.window_size)
        self._drawdown_history: deque = deque(maxlen=self._config.window_size)

        # Current system parameters (tunable)
        self._params: Dict[str, float] = {
            # Confidence thresholds
            "min_confidence": 30.0,       # 0-100
            "high_confidence": 70.0,      # 0-100

            # Allocation
            "max_allocation_pct": 0.25,   # 0-1
            "aggressiveness": 0.5,        # 0-1

            # Risk
            "max_drawdown_pct": 0.15,     # 0-1
            "max_daily_loss_pct": 0.05,   # 0-1
            "max_exposure_pct": 0.8,      # 0-1

            # Learning
            "retrain_frequency": 100,     # trades between retrains
            "weight_adaptation_rate": 0.3, # 0-1

            # Slippage
            "slippage_buffer_bps": 5.0,   # basis points

            # Ensemble
            "consensus_threshold": 0.5,   # 0-1
            "min_active_strategies": 2,   # count
        }

        # Parameter bounds
        self._param_bounds: Dict[str, Tuple[float, float]] = {
            "min_confidence": (10.0, 80.0),
            "high_confidence": (40.0, 95.0),
            "max_allocation_pct": (0.05, 0.50),
            "aggressiveness": (0.1, 1.0),
            "max_drawdown_pct": (0.05, 0.30),
            "max_daily_loss_pct": (0.02, 0.10),
            "max_exposure_pct": (0.3, 1.0),
            "retrain_frequency": (20, 500),
            "weight_adaptation_rate": (0.05, 0.8),
            "slippage_buffer_bps": (1.0, 20.0),
            "consensus_threshold": (0.3, 0.8),
            "min_active_strategies": (1, 5),
        }

        # Adjustment tracking
        self._adjustment_count = 0
        self._last_adjustment_time = 0.0
        self._adjustment_history: List[Dict[str, Any]] = []

        # Regime state
        self._current_regime: str = "neutral"
        self._regime_params: Dict[str, Dict[str, float]] = self._init_regime_params()

        logger.info(
            "AdaptiveController initialized (window=%d, min_samples=%d)",
            self._config.window_size,
            self._config.min_samples,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def record_outcome(
        self,
        accuracy: float,
        sharpe_ratio: Optional[float] = None,
        volatility: Optional[float] = None,
        drawdown: Optional[float] = None,
    ) -> None:
        """Record a prediction outcome for performance tracking.

        Args:
            accuracy: Whether prediction was correct (1.0) or not (0.0)
            sharpe_ratio: Current Sharpe ratio (optional)
            volatility: Current market volatility (optional)
            drawdown: Current drawdown level (optional)
        """
        self._accuracy_history.append(accuracy)

        if sharpe_ratio is not None:
            self._sharpe_history.append(sharpe_ratio)
        if volatility is not None:
            self._volatility_history.append(volatility)
        if drawdown is not None:
            self._drawdown_history.append(drawdown)

    def get_adjustments(self, regime: Optional[str] = None) -> Dict[str, float]:
        """Compute and return parameter adjustments based on recent performance.

        Args:
            regime: Current market regime (optional, for regime-specific tuning)

        Returns:
            Dict of parameter name -> adjusted value.
        """
        if regime:
            self._current_regime = regime

        # Check cooldown
        now = time.time()
        if self._adjustment_count > 0 and \
           self._adjustment_count % self._config.cooldown_periods != 0:
            return dict(self._params)

        # Not enough data
        if len(self._accuracy_history) < self._config.min_samples:
            return dict(self._params)

        # Compute performance metrics
        recent_accuracy = float(np.mean(list(self._accuracy_history)[-20:]))
        recent_sharpe = float(np.mean(list(self._sharpe_history))) if self._sharpe_history else 0.0
        recent_vol = float(np.mean(list(self._volatility_history))) if self._volatility_history else 0.02
        recent_dd = float(np.mean(list(self._drawdown_history))) if self._drawdown_history else 0.0

        # Adjust parameters
        self._adjust_confidence_thresholds(recent_accuracy)
        self._adjust_allocation(recent_accuracy, recent_sharpe)
        self._adjust_risk_limits(recent_dd, recent_vol)
        self._adjust_learning_params(recent_accuracy)
        self._adjust_slippage(recent_vol)
        self._adjust_ensemble_params(recent_accuracy)

        # Apply regime-specific overrides
        self._apply_regime_overrides()

        # Clamp all parameters to bounds
        self._clamp_params()

        # Record adjustment
        self._adjustment_count += 1
        self._last_adjustment_time = now
        self._adjustment_history.append({
            "timestamp": now,
            "params": dict(self._params),
            "metrics": {
                "accuracy": recent_accuracy,
                "sharpe": recent_sharpe,
                "volatility": recent_vol,
                "drawdown": recent_dd,
            },
            "regime": self._current_regime,
        })
        if len(self._adjustment_history) > 100:
            self._adjustment_history.pop(0)

        logger.debug(
            "AdaptiveController adjusted params (acc=%.2f, sharpe=%.2f, regime=%s)",
            recent_accuracy,
            recent_sharpe,
            self._current_regime,
        )

        return dict(self._params)

    def get_status(self) -> Dict[str, Any]:
        """Return monitoring status."""
        recent_acc = float(np.mean(list(self._accuracy_history))) if self._accuracy_history else 0.0
        recent_sharpe = float(np.mean(list(self._sharpe_history))) if self._sharpe_history else 0.0

        return {
            "params": dict(self._params),
            "metrics": {
                "mean_accuracy": round(recent_acc, 4),
                "mean_sharpe": round(recent_sharpe, 4),
                "n_samples": len(self._accuracy_history),
            },
            "regime": self._current_regime,
            "adjustments_made": self._adjustment_count,
            "last_adjustment": self._last_adjustment_time,
        }

    def reset(self) -> None:
        """Reset all learned state to defaults."""
        self._accuracy_history.clear()
        self._sharpe_history.clear()
        self._volatility_history.clear()
        self._drawdown_history.clear()
        self._adjustment_count = 0
        self._last_adjustment_time = 0.0
        self._adjustment_history.clear()
        self._current_regime = "neutral"
        self._params = {
            "min_confidence": 30.0,
            "high_confidence": 70.0,
            "max_allocation_pct": 0.25,
            "aggressiveness": 0.5,
            "max_drawdown_pct": 0.15,
            "max_daily_loss_pct": 0.05,
            "max_exposure_pct": 0.8,
            "retrain_frequency": 100,
            "weight_adaptation_rate": 0.3,
            "slippage_buffer_bps": 5.0,
            "consensus_threshold": 0.5,
            "min_active_strategies": 2,
        }
        logger.info("AdaptiveController reset")

    # ------------------------------------------------------------------
    # Internal: Parameter Adjustments
    # ------------------------------------------------------------------

    def _adjust_confidence_thresholds(self, accuracy: float) -> None:
        """Adjust confidence thresholds based on prediction accuracy.

        When accuracy is high, we can be more selective (raise thresholds).
        When accuracy is low, we lower thresholds to capture more opportunities.
        """
        deviation = accuracy - self._config.accuracy_target
        adjustment = deviation * self._config.adjustment_rate * 50  # scale to ~2.5 per 5% deviation

        self._params["min_confidence"] += adjustment
        self._params["high_confidence"] += adjustment * 0.5

    def _adjust_allocation(self, accuracy: float, sharpe: float) -> None:
        """Adjust allocation aggressiveness based on performance.

        High accuracy + high Sharpe → more aggressive allocation.
        Low accuracy or low Sharpe → more conservative.
        """
        # Composite score: blend accuracy and Sharpe
        acc_score = (accuracy - self._config.accuracy_target) * 2.0  # -1 to 1
        sharpe_score = (sharpe - self._config.sharpe_target) / self._config.sharpe_target  # normalized
        composite = np.clip(acc_score * 0.6 + sharpe_score * 0.4, -1.0, 1.0)

        adjustment = composite * self._config.adjustment_rate * 0.3
        self._params["aggressiveness"] += adjustment
        self._params["max_allocation_pct"] += adjustment * 0.5

    def _adjust_risk_limits(self, drawdown: float, volatility: float) -> None:
        """Tighten risk limits when drawdown or volatility is high.

        High drawdown → reduce max_drawdown and max_daily_loss.
        High volatility → reduce max_exposure.
        """
        # Drawdown-based tightening
        if drawdown > 0.05:  # >5% drawdown
            tighten = min(0.05, (drawdown - 0.05) * 0.5)
            self._params["max_drawdown_pct"] -= tighten
            self._params["max_daily_loss_pct"] -= tighten * 0.5

        # Volatility-based tightening
        if volatility > 0.04:  # >4% daily vol
            vol_tighten = min(0.1, (volatility - 0.04) * 2.0)
            self._params["max_exposure_pct"] -= vol_tighten
            self._params["max_allocation_pct"] -= vol_tighten * 0.3

        # Recovery: if drawdown is low and volatility is low, ease limits
        if drawdown < 0.02 and volatility < 0.02:
            self._params["max_drawdown_pct"] += 0.01
            self._params["max_exposure_pct"] += 0.02

    def _adjust_learning_params(self, accuracy: float) -> None:
        """Adjust learning-related parameters.

        Low accuracy → retrain more frequently, adapt weights faster.
        High accuracy → maintain current settings.
        """
        if accuracy < self._config.accuracy_target - 0.05:
            # Performance degrading: retrain more, adapt faster
            self._params["retrain_frequency"] -= 10
            self._params["weight_adaptation_rate"] += 0.02
        elif accuracy > self._config.accuracy_target + 0.05:
            # Good performance: retrain less, stabilize weights
            self._params["retrain_frequency"] += 5
            self._params["weight_adaptation_rate"] -= 0.01

    def _adjust_slippage(self, volatility: float) -> None:
        """Adjust slippage buffer based on market volatility.

        High volatility → increase slippage buffer (more conservative).
        Low volatility → decrease slippage buffer (tighter execution).
        """
        target_slippage = 5.0 + volatility * 200  # e.g., 5bps + 0.03*200 = 11bps
        current = self._params["slippage_buffer_bps"]
        self._params["slippage_buffer_bps"] += (target_slippage - current) * 0.1

    def _adjust_ensemble_params(self, accuracy: float) -> None:
        """Adjust ensemble parameters based on accuracy.

        Low accuracy → require higher consensus, more strategies.
        High accuracy → can be more permissive.
        """
        if accuracy < self._config.accuracy_target - 0.05:
            self._params["consensus_threshold"] += 0.02
            self._params["min_active_strategies"] = min(
                5, int(self._params["min_active_strategies"]) + 1
            )
        elif accuracy > self._config.accuracy_target + 0.05:
            self._params["consensus_threshold"] -= 0.01
            self._params["min_active_strategies"] = max(
                1, int(self._params["min_active_strategies"]) - 1
            )

    def _apply_regime_overrides(self) -> None:
        """Apply regime-specific parameter overrides."""
        regime_overrides = self._regime_params.get(self._current_regime, {})

        # Blend regime params with current params (30% regime, 70% current)
        for key, regime_val in regime_overrides.items():
            if key in self._params:
                self._params[key] = self._params[key] * 0.7 + regime_val * 0.3

    def _clamp_params(self) -> None:
        """Clamp all parameters to their defined bounds."""
        for key, (low, high) in self._param_bounds.items():
            if key in self._params:
                self._params[key] = float(np.clip(self._params[key], low, high))

        # Integer params
        self._params["min_active_strategies"] = float(
            round(self._params["min_active_strategies"])
        )
        self._params["retrain_frequency"] = float(
            max(20, round(self._params["retrain_frequency"]))
        )

    # ------------------------------------------------------------------
    # Internal: Regime-Specific Defaults
    # ------------------------------------------------------------------

    def _init_regime_params(self) -> Dict[str, Dict[str, float]]:
        """Initialize regime-specific parameter overrides."""
        return {
            "volatile_bull": {
                "aggressiveness": 0.7,
                "max_allocation_pct": 0.20,
                "max_exposure_pct": 0.6,
                "slippage_buffer_bps": 10.0,
                "consensus_threshold": 0.6,
                "min_confidence": 40.0,
            },
            "volatile_bear": {
                "aggressiveness": 0.3,
                "max_allocation_pct": 0.10,
                "max_exposure_pct": 0.4,
                "slippage_buffer_bps": 12.0,
                "consensus_threshold": 0.7,
                "min_confidence": 50.0,
                "max_drawdown_pct": 0.10,
            },
            "volatile": {
                "aggressiveness": 0.4,
                "max_allocation_pct": 0.15,
                "max_exposure_pct": 0.5,
                "slippage_buffer_bps": 10.0,
                "consensus_threshold": 0.6,
                "min_confidence": 45.0,
            },
            "ranging": {
                "aggressiveness": 0.4,
                "max_allocation_pct": 0.20,
                "weight_adaptation_rate": 0.4,
                "min_confidence": 35.0,
            },
            "trending_bull": {
                "aggressiveness": 0.8,
                "max_allocation_pct": 0.30,
                "max_exposure_pct": 0.9,
                "consensus_threshold": 0.4,
                "min_confidence": 25.0,
                "slippage_buffer_bps": 4.0,
            },
            "trending_bear": {
                "aggressiveness": 0.5,
                "max_allocation_pct": 0.15,
                "max_exposure_pct": 0.5,
                "consensus_threshold": 0.6,
                "min_confidence": 40.0,
                "slippage_buffer_bps": 6.0,
            },
            "neutral": {
                "aggressiveness": 0.5,
                "max_allocation_pct": 0.25,
                "min_confidence": 30.0,
                "consensus_threshold": 0.5,
            },
        }
