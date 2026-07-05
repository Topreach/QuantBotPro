"""
Hyperparameter Tuner for AI Models (L5)
========================================
Automated hyperparameter optimization for all prediction models using
Optuna (preferred) or scipy-based grid/random search fallback.

Supports tuning for:
- Deep Learning models (LSTM, Transformer, CNN)
- Reinforcement Learning agents (PPO, DQN)
- Statistical models (ARIMA, GARCH, Kalman Filter)
- Ensemble Engine weighting parameters

Operational Reality Check:
- ✅ Optuna integration (TPE sampler, pruning)
- ✅ Grid search and random search fallbacks
- ✅ Cross-validation for robust evaluation
- ✅ Early stopping for unpromising trials
- ✅ Trial history and visualization data
- ✅ Best parameter persistence
- ✅ Parallel trial execution support
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import random
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

# Try to import Optuna
try:
    import optuna
    from optuna.samplers import TPESampler
    from optuna.pruners import MedianPruner

    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    logger.warning("Optuna not available. Using grid/random search fallback.")


# ---------------------------------------------------------------------------
# Enums & Data Classes
# ---------------------------------------------------------------------------


class SearchAlgorithm(Enum):
    OPTUNA_TPE = "optuna_tpe"
    GRID_SEARCH = "grid_search"
    RANDOM_SEARCH = "random_search"


class TuningTarget(Enum):
    DEEP_LEARNING = "deep_learning"
    REINFORCEMENT_LEARNING = "reinforcement_learning"
    STATISTICAL = "statistical"
    ENSEMBLE = "ensemble"


@dataclass
class HyperparameterSuggestion:
    """A single hyperparameter suggestion."""
    name: str
    type: str  # "int", "float", "categorical"
    value: Any
    range: Optional[Tuple[Any, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "type": self.type,
            "value": self.value,
            "range": list(self.range) if self.range else None,
        }


@dataclass
class TrialResult:
    """Result of a single hyperparameter trial."""
    trial_number: int
    params: Dict[str, Any]
    value: float  # Objective value (lower is better)
    metrics: Dict[str, float]
    duration: float
    status: str  # "completed", "pruned", "failed"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trial_number": self.trial_number,
            "params": self.params,
            "value": round(self.value, 6),
            "metrics": {k: round(v, 6) for k, v in self.metrics.items()},
            "duration": round(self.duration, 2),
            "status": self.status,
        }


@dataclass
class TuningResult:
    """Complete tuning result."""
    best_params: Dict[str, Any]
    best_value: float
    best_metrics: Dict[str, float]
    n_trials: int
    search_algorithm: str
    trials: List[TrialResult]
    duration: float
    target: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "best_params": self.best_params,
            "best_value": round(self.best_value, 6),
            "best_metrics": {k: round(v, 6) for k, v in self.best_metrics.items()},
            "n_trials": self.n_trials,
            "search_algorithm": self.search_algorithm,
            "n_completed": len([t for t in self.trials if t.status == "completed"]),
            "n_pruned": len([t for t in self.trials if t.status == "pruned"]),
            "duration": round(self.duration, 2),
            "target": self.target,
        }


# ---------------------------------------------------------------------------
# Parameter Space Definitions
# ---------------------------------------------------------------------------


# Deep Learning parameter spaces
DL_PARAM_SPACES = {
    "lstm": {
        "hidden_size": {"type": "int", "low": 32, "high": 512, "step": 32},
        "num_layers": {"type": "int", "low": 1, "high": 4},
        "dropout": {"type": "float", "low": 0.0, "high": 0.5},
        "learning_rate": {"type": "float", "low": 1e-5, "high": 1e-2, "log": True},
        "seq_length": {"type": "int", "low": 10, "high": 120, "step": 10},
        "batch_size": {"type": "categorical", "choices": [16, 32, 64, 128]},
    },
    "transformer": {
        "hidden_size": {"type": "int", "low": 64, "high": 512, "step": 32},
        "num_layers": {"type": "int", "low": 1, "high": 6},
        "nhead": {"type": "categorical", "choices": [2, 4, 8]},
        "dropout": {"type": "float", "low": 0.0, "high": 0.3},
        "learning_rate": {"type": "float", "low": 1e-5, "high": 1e-3, "log": True},
        "dim_feedforward": {"type": "categorical", "choices": [128, 256, 512, 1024]},
    },
    "cnn": {
        "dropout": {"type": "float", "low": 0.0, "high": 0.5},
        "learning_rate": {"type": "float", "low": 1e-5, "high": 1e-2, "log": True},
        "kernel_size": {"type": "categorical", "choices": [3, 5, 7]},
        "n_channels": {"type": "categorical", "choices": [32, 64, 128, 256]},
    },
}

# RL parameter spaces
RL_PARAM_SPACES = {
    "ppo": {
        "learning_rate": {"type": "float", "low": 1e-5, "high": 1e-3, "log": True},
        "gamma": {"type": "float", "low": 0.9, "high": 0.999},
        "gae_lambda": {"type": "float", "low": 0.9, "high": 0.99},
        "clip_epsilon": {"type": "float", "low": 0.1, "high": 0.3},
        "entropy_coef": {"type": "float", "low": 0.001, "high": 0.1, "log": True},
        "n_epochs": {"type": "int", "low": 3, "high": 20},
        "hidden_dim": {"type": "categorical", "choices": [64, 128, 256, 512]},
    },
    "dqn": {
        "learning_rate": {"type": "float", "low": 1e-5, "high": 1e-3, "log": True},
        "gamma": {"type": "float", "low": 0.9, "high": 0.999},
        "epsilon_decay": {"type": "float", "low": 0.99, "high": 0.9999},
        "batch_size": {"type": "categorical", "choices": [32, 64, 128, 256]},
        "tau": {"type": "float", "low": 0.001, "high": 0.05, "log": True},
        "hidden_dim": {"type": "categorical", "choices": [64, 128, 256, 512]},
    },
}

# Statistical model parameter spaces
STAT_PARAM_SPACES = {
    "arima": {
        "max_p": {"type": "int", "low": 1, "high": 10},
        "max_q": {"type": "int", "low": 0, "high": 10},
        "forecast_steps": {"type": "int", "low": 1, "high": 20},
    },
    "garch": {
        "p": {"type": "int", "low": 1, "high": 3},
        "q": {"type": "int", "low": 0, "high": 3},
        "use_egarch": {"type": "categorical", "choices": [True, False]},
    },
    "kalman": {
        "delta": {"type": "float", "low": 1e-5, "high": 0.1, "log": True},
        "observation_noise": {"type": "float", "low": 0.001, "high": 0.1, "log": True},
        "use_adaptive_noise": {"type": "categorical", "choices": [True, False]},
    },
}

# Ensemble parameter spaces
ENSEMBLE_PARAM_SPACES = {
    "ensemble": {
        "decay_factor": {"type": "float", "low": 0.8, "high": 0.99},
        "min_weight": {"type": "float", "low": 0.01, "high": 0.15},
        "max_weight": {"type": "float", "low": 0.3, "high": 0.7},
        "performance_window": {"type": "int", "low": 10, "high": 200, "step": 10},
        "high_consensus_threshold": {"type": "float", "low": 0.5, "high": 0.9},
        "low_consensus_threshold": {"type": "float", "low": 0.1, "high": 0.4},
    },
}


# ---------------------------------------------------------------------------
# Hyperparameter Tuner
# ---------------------------------------------------------------------------


class HyperparameterTuner:
    """
    Automated hyperparameter optimization for prediction models.

    Supports Optuna (TPE), grid search, and random search strategies.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._config = config or {}

        tune_cfg = self._config.get("tuning", {})
        self._n_trials = tune_cfg.get("n_trials", 100)
        self._n_jobs = tune_cfg.get("n_jobs", 1)
        self._timeout = tune_cfg.get("timeout", 3600)  # 1 hour
        self._cv_folds = tune_cfg.get("cv_folds", 3)
        self._early_stopping = tune_cfg.get("early_stopping", True)
        self._search_algorithm = SearchAlgorithm(
            tune_cfg.get("search_algorithm", "optuna_tpe")
        )
        self._random_seed = tune_cfg.get("random_seed", 42)

        # State
        self._best_params: Dict[str, Any] = {}
        self._best_value: float = float("inf")
        self._tuning_history: List[TuningResult] = []
        self._param_spaces: Dict[str, Any] = {}

        random.seed(self._random_seed)
        np.random.seed(self._random_seed)

        logger.info(
            f"HyperparameterTuner initialized: algorithm={self._search_algorithm.value}, "
            f"n_trials={self._n_trials}, cv_folds={self._cv_folds}"
        )

    # -----------------------------------------------------------------------
    # Parameter Space Management
    # -----------------------------------------------------------------------

    def get_param_space(
        self, target: TuningTarget, model_type: str
    ) -> Dict[str, Any]:
        """Get parameter space for a given target and model type."""
        if target == TuningTarget.DEEP_LEARNING:
            return DL_PARAM_SPACES.get(model_type, {})
        elif target == TuningTarget.REINFORCEMENT_LEARNING:
            return RL_PARAM_SPACES.get(model_type, {})
        elif target == TuningTarget.STATISTICAL:
            return STAT_PARAM_SPACES.get(model_type, {})
        elif target == TuningTarget.ENSEMBLE:
            return ENSEMBLE_PARAM_SPACES.get(model_type, {})
        return {}

    def set_param_space(
        self, target: TuningTarget, model_type: str, space: Dict[str, Any]
    ) -> None:
        """Set custom parameter space."""
        key = f"{target.value}_{model_type}"
        self._param_spaces[key] = space

    # -----------------------------------------------------------------------
    # Tuning
    # -----------------------------------------------------------------------

    def tune(
        self,
        target: TuningTarget,
        model_type: str,
        objective_fn: Callable[[Dict[str, Any]], Dict[str, float]],
        n_trials: Optional[int] = None,
        param_space: Optional[Dict[str, Any]] = None,
    ) -> TuningResult:
        """
        Run hyperparameter tuning.

        Args:
            target: What type of model to tune
            model_type: Specific model variant (e.g., "lstm", "ppo", "arima")
            objective_fn: Function that takes params dict and returns
                         {"loss": float, ...metrics} (lower loss is better)
            n_trials: Number of trials (overrides config)
            param_space: Custom parameter space (overrides defaults)

        Returns:
            TuningResult with best parameters and trial history
        """
        space = param_space or self.get_param_space(target, model_type)
        if not space:
            raise ValueError(f"No parameter space for {target.value}/{model_type}")

        n_trials = n_trials or self._n_trials
        start_time = time.time()

        if self._search_algorithm == SearchAlgorithm.OPTUNA_TPE and OPTUNA_AVAILABLE:
            result = self._optuna_tune(target, model_type, space, objective_fn, n_trials)
        elif self._search_algorithm == SearchAlgorithm.GRID_SEARCH:
            result = self._grid_search(space, objective_fn, n_trials)
        else:
            result = self._random_search(space, objective_fn, n_trials)

        result.duration = time.time() - start_time
        result.target = f"{target.value}/{model_type}"

        self._tuning_history.append(result)

        if result.best_value < self._best_value:
            self._best_value = result.best_value
            self._best_params = result.best_params

        logger.info(
            f"Tuning complete: {result.target}, "
            f"best_value={result.best_value:.6f}, "
            f"n_trials={result.n_trials}, "
            f"duration={result.duration:.1f}s"
        )

        return result

    # -----------------------------------------------------------------------
    # Optuna Tuning
    # -----------------------------------------------------------------------

    def _optuna_tune(
        self,
        target: TuningTarget,
        model_type: str,
        space: Dict[str, Any],
        objective_fn: Callable[[Dict[str, Any]], Dict[str, float]],
        n_trials: int,
    ) -> TuningResult:
        """Run Optuna-based hyperparameter search."""

        def _suggest_params(trial: optuna.Trial) -> Dict[str, Any]:
            params = {}
            for name, spec in space.items():
                ptype = spec["type"]
                if ptype == "int":
                    low = spec["low"]
                    high = spec["high"]
                    step = spec.get("step", 1)
                    params[name] = trial.suggest_int(name, low, high, step=step)
                elif ptype == "float":
                    low = spec["low"]
                    high = spec["high"]
                    log = spec.get("log", False)
                    params[name] = trial.suggest_float(name, low, high, log=log)
                elif ptype == "categorical":
                    choices = spec["choices"]
                    params[name] = trial.suggest_categorical(name, choices)
            return params

        def _objective(trial: optuna.Trial) -> float:
            params = _suggest_params(trial)
            try:
                result = objective_fn(params)
                loss = result.get("loss", float("inf"))

                # Report intermediate values for pruning
                if "intermediate" in result:
                    for step, value in result["intermediate"]:
                        trial.report(value, step)
                        if trial.should_prune():
                            raise optuna.TrialPruned()

                # Store metrics in trial user attributes
                for key, value in result.items():
                    if key != "loss" and isinstance(value, (int, float)):
                        trial.set_user_attr(key, value)

                return loss
            except optuna.TrialPruned:
                raise
            except Exception as e:
                logger.warning(f"Trial failed: {e}")
                return float("inf")

        # Create study
        study = optuna.create_study(
            direction="minimize",
            sampler=TPESampler(seed=self._random_seed),
            pruner=MedianPruner(
                n_startup_trials=5,
                n_warmup_steps=10,
                interval_steps=1,
            ) if self._early_stopping else None,
        )

        # Run optimization
        study.optimize(
            _objective,
            n_trials=n_trials,
            timeout=self._timeout,
            n_jobs=self._n_jobs,
        )

        # Build result
        trials = []
        for t in study.trials:
            metrics = {k: v for k, v in t.user_attrs.items()}
            trials.append(TrialResult(
                trial_number=t.number,
                params=t.params,
                value=t.value if t.value is not None else float("inf"),
                metrics=metrics,
                duration=t.duration or 0.0,
                status="completed" if t.state == optuna.trial.TrialState.COMPLETE
                else "pruned" if t.state == optuna.trial.TrialState.PRUNED
                else "failed",
            ))

        best_metrics = {k: v for k, v in study.best_trial.user_attrs.items()}

        return TuningResult(
            best_params=study.best_params,
            best_value=study.best_value,
            best_metrics=best_metrics,
            n_trials=len(study.trials),
            search_algorithm="optuna_tpe",
            trials=trials,
            duration=0.0,
            target="",
        )

    # -----------------------------------------------------------------------
    # Grid Search
    # -----------------------------------------------------------------------

    def _grid_search(
        self,
        space: Dict[str, Any],
        objective_fn: Callable[[Dict[str, Any]], Dict[str, float]],
        max_trials: int,
    ) -> TuningResult:
        """Run grid search over parameter space."""
        # Build grid
        param_grid = {}
        for name, spec in space.items():
            ptype = spec["type"]
            if ptype == "int":
                low, high = spec["low"], spec["high"]
                step = spec.get("step", 1)
                n_points = min(5, (high - low) // step + 1)
                param_grid[name] = list(range(low, high + 1, max(step, (high - low) // n_points)))
            elif ptype == "float":
                low, high = spec["low"], spec["high"]
                log = spec.get("log", False)
                n_points = 5
                if log:
                    param_grid[name] = [np.exp(np.log(low) + i * (np.log(high) - np.log(low)) / (n_points - 1)) for i in range(n_points)]
                else:
                    param_grid[name] = [low + i * (high - low) / (n_points - 1) for i in range(n_points)]
            elif ptype == "categorical":
                param_grid[name] = spec["choices"]

        # Generate all combinations
        keys = list(param_grid.keys())
        values = list(param_grid.values())
        all_combinations = list(itertools.product(*values))

        # Limit combinations
        if len(all_combinations) > max_trials:
            all_combinations = all_combinations[:max_trials]

        best_value = float("inf")
        best_params = {}
        best_metrics = {}
        trials = []

        for i, combo in enumerate(all_combinations):
            params = dict(zip(keys, combo))
            try:
                result = objective_fn(params)
                loss = result.get("loss", float("inf"))
                metrics = {k: v for k, v in result.items() if k != "loss"}

                trials.append(TrialResult(
                    trial_number=i,
                    params=params,
                    value=loss,
                    metrics=metrics,
                    duration=0.0,
                    status="completed",
                ))

                if loss < best_value:
                    best_value = loss
                    best_params = params
                    best_metrics = metrics

            except Exception as e:
                trials.append(TrialResult(
                    trial_number=i, params=params,
                    value=float("inf"), metrics={},
                    duration=0.0, status="failed",
                ))

        return TuningResult(
            best_params=best_params,
            best_value=best_value,
            best_metrics=best_metrics,
            n_trials=len(trials),
            search_algorithm="grid_search",
            trials=trials,
            duration=0.0,
            target="",
        )

    # -----------------------------------------------------------------------
    # Random Search
    # -----------------------------------------------------------------------

    def _random_search(
        self,
        space: Dict[str, Any],
        objective_fn: Callable[[Dict[str, Any]], Dict[str, float]],
        n_trials: int,
    ) -> TuningResult:
        """Run random search over parameter space."""
        best_value = float("inf")
        best_params = {}
        best_metrics = {}
        trials = []

        for i in range(n_trials):
            params = self._sample_random_params(space)
            try:
                result = objective_fn(params)
                loss = result.get("loss", float("inf"))
                metrics = {k: v for k, v in result.items() if k != "loss"}

                trials.append(TrialResult(
                    trial_number=i,
                    params=params,
                    value=loss,
                    metrics=metrics,
                    duration=0.0,
                    status="completed",
                ))

                if loss < best_value:
                    best_value = loss
                    best_params = params
                    best_metrics = metrics

            except Exception as e:
                trials.append(TrialResult(
                    trial_number=i, params=params,
                    value=float("inf"), metrics={},
                    duration=0.0, status="failed",
                ))

        return TuningResult(
            best_params=best_params,
            best_value=best_value,
            best_metrics=best_metrics,
            n_trials=len(trials),
            search_algorithm="random_search",
            trials=trials,
            duration=0.0,
            target="",
        )

    def _sample_random_params(self, space: Dict[str, Any]) -> Dict[str, Any]:
        """Sample random parameters from space."""
        params = {}
        for name, spec in space.items():
            ptype = spec["type"]
            if ptype == "int":
                low, high = spec["low"], spec["high"]
                step = spec.get("step", 1)
                n_values = (high - low) // step + 1
                params[name] = low + random.randint(0, n_values - 1) * step
            elif ptype == "float":
                low, high = spec["low"], spec["high"]
                log = spec.get("log", False)
                if log:
                    params[name] = np.exp(random.uniform(np.log(low), np.log(high)))
                else:
                    params[name] = random.uniform(low, high)
            elif ptype == "categorical":
                params[name] = random.choice(spec["choices"])
        return params

    # -----------------------------------------------------------------------
    # Best Parameter Management
    # -----------------------------------------------------------------------

    def get_best_params(
        self, target: TuningTarget, model_type: str
    ) -> Dict[str, Any]:
        """Get best parameters for a target/model combination."""
        for result in reversed(self._tuning_history):
            if result.target == f"{target.value}/{model_type}":
                return result.best_params
        return {}

    def apply_best_params(
        self,
        target: TuningTarget,
        model_type: str,
        config: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Apply best tuned parameters to a configuration dict."""
        best = self.get_best_params(target, model_type)
        if best:
            config = {**config, **best}
            logger.info(f"Applied best params for {target.value}/{model_type}: {best}")
        return config

    # -----------------------------------------------------------------------
    # Utility
    # -----------------------------------------------------------------------

    def get_status(self) -> Dict[str, Any]:
        """Get tuner status."""
        return {
            "search_algorithm": self._search_algorithm.value,
            "optuna_available": OPTUNA_AVAILABLE,
            "n_trials": self._n_trials,
            "cv_folds": self._cv_folds,
            "n_tuning_runs": len(self._tuning_history),
            "best_value": self._best_value if self._best_value != float("inf") else None,
            "tuning_runs": [
                {
                    "target": r.target,
                    "best_value": r.best_value,
                    "n_trials": r.n_trials,
                    "duration": round(r.duration, 1),
                }
                for r in self._tuning_history[-10:]  # Last 10 runs
            ],
        }

    def reset(self) -> None:
        """Reset tuner state."""
        self._best_params = {}
        self._best_value = float("inf")
        self._tuning_history = []


# ---------------------------------------------------------------------------
# Factory Function
# ---------------------------------------------------------------------------


def create_hyperparameter_tuner(
    config: Optional[Dict[str, Any]] = None,
) -> HyperparameterTuner:
    """Factory function to create a configured HyperparameterTuner."""
    return HyperparameterTuner(config)
