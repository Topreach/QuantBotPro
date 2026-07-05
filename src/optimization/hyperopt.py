"""
Automatic Hyperparameter Optimization Framework

Provides structured search spaces and optimization algorithms for tuning
system parameters across strategy, ensemble, meta-learner, and adaptive
controller components. Supports random search and simple Bayesian optimization.
"""

from __future__ import annotations

import logging
import time
import math
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class ParamType(Enum):
    """Parameter type enumeration."""
    FLOAT = "float"
    INT = "int"
    CATEGORICAL = "categorical"


@dataclass
class ParamDef:
    """Definition of a single hyperparameter."""

    name: str
    type: ParamType
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    categories: Optional[List[Any]] = None
    default: Optional[Any] = None
    description: str = ""

    def sample(self) -> Any:
        """Sample a random value from this parameter's domain."""
        if self.type == ParamType.FLOAT:
            assert self.min_value is not None and self.max_value is not None
            return random.uniform(self.min_value, self.max_value)
        elif self.type == ParamType.INT:
            assert self.min_value is not None and self.max_value is not None
            return random.randint(int(self.min_value), int(self.max_value))
        elif self.type == ParamType.CATEGORICAL:
            assert self.categories is not None
            return random.choice(self.categories)
        return self.default


@dataclass
class SearchSpace:
    """Collection of hyperparameters defining a search space."""

    params: List[ParamDef] = field(default_factory=list)

    def add_float(
        self,
        name: str,
        min_val: float,
        max_val: float,
        default: Optional[float] = None,
        description: str = "",
    ) -> "SearchSpace":
        """Add a float parameter."""
        self.params.append(ParamDef(
            name=name,
            type=ParamType.FLOAT,
            min_value=min_val,
            max_value=max_val,
            default=default or (min_val + max_val) / 2.0,
            description=description,
        ))
        return self

    def add_int(
        self,
        name: str,
        min_val: int,
        max_val: int,
        default: Optional[int] = None,
        description: str = "",
    ) -> "SearchSpace":
        """Add an integer parameter."""
        self.params.append(ParamDef(
            name=name,
            type=ParamType.INT,
            min_value=float(min_val),
            max_value=float(max_val),
            default=float(default) if default is not None else None,
            description=description,
        ))
        return self

    def add_categorical(
        self,
        name: str,
        categories: List[Any],
        default: Optional[Any] = None,
        description: str = "",
    ) -> "SearchSpace":
        """Add a categorical parameter."""
        self.params.append(ParamDef(
            name=name,
            type=ParamType.CATEGORICAL,
            categories=categories,
            default=default or categories[0],
            description=description,
        ))
        return self

    def sample(self) -> Dict[str, Any]:
        """Sample a random configuration from this search space."""
        return {p.name: p.sample() for p in self.params}

    @staticmethod
    def default_strategy_space() -> "SearchSpace":
        """Default search space for strategy weighting parameters."""
        return (SearchSpace()
            .add_float("min_confidence", 0.10, 0.60, 0.30,
                       "Minimum confidence threshold for strategy activation")
            .add_float("high_confidence", 0.50, 0.90, 0.70,
                       "Threshold for high-confidence classification")
            .add_float("consensus_threshold", 0.30, 0.80, 0.50,
                       "Minimum consensus for ensemble agreement")
            .add_int("min_active_strategies", 1, 5, 2,
                     "Minimum number of active strategies required")
            .add_float("weight_adaptation_rate", 0.10, 0.50, 0.25,
                       "Rate at which strategy weights adapt to performance")
        )

    @staticmethod
    def default_ensemble_space() -> "SearchSpace":
        """Default search space for ensemble engine parameters."""
        return (SearchSpace()
            .add_float("confidence_base", 0.50, 0.90, 0.70,
                       "Base confidence level for ensemble predictions")
            .add_float("consensus_bonus_multiplier", 10.0, 40.0, 20.0,
                       "Multiplier for consensus contribution to confidence score")
            .add_float("n_models_bonus", 1.0, 5.0, 3.0,
                       "Bonus per active model in confidence score")
            .add_float("uncertainty_penalty_multiplier", 5.0, 25.0, 15.0,
                       "Penalty multiplier for prediction uncertainty")
        )

    @staticmethod
    def default_meta_learner_space() -> "SearchSpace":
        """Default search space for meta-learner parameters."""
        return (SearchSpace()
            .add_int("min_samples", 20, 200, 50,
                     "Minimum samples before meta-learner activates")
            .add_int("retrain_interval", 50, 500, 100,
                     "Samples between retraining the meta-model")
            .add_float("learning_rate", 0.001, 0.1, 0.01,
                       "Learning rate for online logistic regression")
            .add_float("regularization", 0.0001, 0.01, 0.001,
                       "L2 regularization strength")
            .add_categorical("use_random_forest", [True, False], True,
                             "Use Random Forest instead of Logistic Regression")
        )

    @staticmethod
    def default_adaptive_controller_space() -> "SearchSpace":
        """Default search space for adaptive controller parameters."""
        return (SearchSpace()
            .add_float("adjustment_rate", 0.01, 0.20, 0.05,
                       "Rate at which the controller adjusts parameters")
            .add_float("max_adjustment", 0.10, 0.50, 0.25,
                       "Maximum single adjustment magnitude")
            .add_int("cooldown_periods", 5, 30, 10,
                     "Periods between consecutive adjustments")
            .add_float("accuracy_target", 0.45, 0.65, 0.55,
                       "Target accuracy for the controller")
            .add_float("sharpe_target", 1.0, 3.0, 2.0,
                       "Target Sharpe ratio for the controller")
            .add_int("window_size", 20, 100, 50,
                     "Lookback window for performance evaluation")
        )


@dataclass
class OptimizationResult:
    """Result of a hyperparameter optimization run."""

    best_params: Dict[str, Any]
    best_score: float
    all_scores: List[Tuple[Dict[str, Any], float]]
    n_trials: int
    duration_seconds: float
    method: str

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "best_params": self.best_params,
            "best_score": round(self.best_score, 6),
            "n_trials": self.n_trials,
            "duration_seconds": round(self.duration_seconds, 2),
            "method": self.method,
            "all_scores": [
                {"params": p, "score": round(s, 6)}
                for p, s in self.all_scores
            ],
        }


class HyperparameterOptimizer:
    """
    Hyperparameter optimization engine supporting random search and
    simple Bayesian optimization.

    The optimizer evaluates configurations from a SearchSpace against
    an objective function and returns the best-performing configuration.

    Usage:
        space = SearchSpace.default_ensemble_space()
        optimizer = HyperparameterOptimizer(space, method="bayesian")

        def objective(params):
            engine = EnsembleEngine(params)
            # ... run evaluation ...
            return accuracy

        result = optimizer.optimize(objective, n_trials=50)
        print(f"Best params: {result.best_params}")
    """

    def __init__(
        self,
        search_space: SearchSpace,
        method: str = "auto",
    ):
        """
        Args:
            search_space: The parameter space to search
            method: "random_search", "bayesian", or "auto"
                    "auto" uses Bayesian if scipy is available
        """
        self._space = search_space
        self._method = method

        # Check scipy availability for Bayesian method
        self._scipy_available = False
        if method == "bayesian" or method == "auto":
            try:
                import scipy  # noqa: F401
                self._scipy_available = True
            except ImportError:
                if method == "bayesian":
                    logger.warning(
                        "scipy not available, falling back to random search"
                    )
                self._scipy_available = False

        if method == "auto":
            self._method = "bayesian" if self._scipy_available else "random_search"

        # History for Bayesian proposal
        self._trial_history: List[Tuple[Dict[str, Any], float]] = []

        logger.info(
            "HyperparameterOptimizer initialized: %d params, method=%s",
            len(search_space.params),
            self._method,
        )

    def optimize(
        self,
        objective_fn: Callable[[Dict[str, Any]], float],
        n_trials: int = 50,
        n_initial: int = 10,
        maximize: bool = True,
        progress_callback: Optional[Callable[[int, int, float], None]] = None,
    ) -> OptimizationResult:
        """
        Run hyperparameter optimization.

        Args:
            objective_fn: Function that takes params dict and returns a score
            n_trials: Total number of trials to run
            n_initial: Number of random trials before switching to Bayesian
            maximize: If True, higher scores are better
            progress_callback: Optional callback(trial_idx, n_trials, best_score)

        Returns:
            OptimizationResult with best parameters and full history
        """
        start_time = time.time()
        self._trial_history.clear()

        best_score = -float("inf") if maximize else float("inf")
        best_params: Dict[str, Any] = {}
        all_scores: List[Tuple[Dict[str, Any], float]] = []

        for trial in range(n_trials):
            # Propose next configuration
            if (
                self._method == "bayesian"
                and trial >= n_initial
                and len(self._trial_history) >= n_initial
            ):
                params = self._propose_bayesian()
            else:
                params = self._space.sample()

            # Evaluate
            try:
                score = objective_fn(params)
            except Exception as e:
                logger.warning(f"Trial {trial} failed: {e}")
                score = -float("inf") if maximize else float("inf")

            # Track
            self._trial_history.append((params, score))
            all_scores.append((dict(params), score))

            # Update best
            is_better = (
                (score > best_score) if maximize else (score < best_score)
            )
            if is_better:
                best_score = score
                best_params = dict(params)

            # Progress callback
            if progress_callback:
                progress_callback(trial + 1, n_trials, best_score)

        duration = time.time() - start_time

        logger.info(
            "Optimization complete: %d trials in %.1fs, best score=%.6f",
            n_trials,
            duration,
            best_score,
        )

        return OptimizationResult(
            best_params=best_params,
            best_score=best_score,
            all_scores=all_scores,
            n_trials=n_trials,
            duration_seconds=duration,
            method=self._method,
        )

    def _propose_bayesian(self) -> Dict[str, Any]:
        """
        Propose a new configuration using simple Bayesian-inspired sampling.

        Uses the best-performing configurations from history and applies
        Gaussian perturbation scaled to 10-15% of each parameter's range.
        """
        if not self._trial_history:
            return self._space.sample()

        # Sort by score descending
        sorted_history = sorted(
            self._trial_history, key=lambda x: x[1], reverse=True
        )

        # Use top 20% of configurations as seeds
        n_top = max(1, len(sorted_history) // 5)
        top_configs = [h[0] for h in sorted_history[:n_top]]

        # Pick a random seed from top configs
        seed = random.choice(top_configs)

        # Perturb each parameter
        proposal = {}
        for param in self._space.params:
            if param.name not in seed:
                proposal[param.name] = param.sample()
                continue

            base_value = seed[param.name]

            if param.type == ParamType.CATEGORICAL:
                # 30% chance to explore, 70% to use seed value
                if random.random() < 0.3:
                    proposal[param.name] = param.sample()
                else:
                    proposal[param.name] = base_value

            elif param.type == ParamType.INT:
                assert param.min_value is not None and param.max_value is not None
                range_size = param.max_value - param.min_value
                std = range_size * 0.12  # 12% of range
                perturbed = base_value + random.gauss(0, std)
                proposal[param.name] = int(
                    max(param.min_value, min(param.max_value, round(perturbed)))
                )

            else:  # FLOAT
                assert param.min_value is not None and param.max_value is not None
                range_size = param.max_value - param.min_value
                std = range_size * 0.12  # 12% of range
                perturbed = base_value + random.gauss(0, std)
                proposal[param.name] = max(
                    param.min_value, min(param.max_value, perturbed)
                )

        return proposal
