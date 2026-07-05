"""
Walk-Forward Validation Framework

Rolling window validation that tests model performance across multiple market regimes.
Provides realistic performance estimates and detects overfitting by evaluating on
out-of-sample data across sequential time periods.
"""

from __future__ import annotations

import time
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
from enum import Enum

import numpy as np

logger = logging.getLogger(__name__)


class ValidationStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class WalkForwardConfig:
    """Configuration for walk-forward validation."""
    window_size: int = 100          # Training window size (periods)
    test_size: int = 20             # Test window size (periods)
    step_size: int = 20             # Step size between windows
    min_train_size: int = 50        # Minimum training samples required
    n_windows: Optional[int] = None  # Max windows to evaluate (None = all)
    metrics: List[str] = field(default_factory=lambda: [
        "accuracy", "precision", "recall", "f1",
        "sharpe_ratio", "max_drawdown", "calibration_error",
        "brier_score", "profit_factor", "win_rate"
    ])
    require_positive_sharpe: bool = False  # Flag windows with negative Sharpe


@dataclass
class WindowResult:
    """Results from a single validation window."""
    window_idx: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int
    metrics: Dict[str, float]
    n_train: int
    n_test: int
    regime: Optional[str] = None
    is_stable: bool = True
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "window_idx": self.window_idx,
            "train_start": self.train_start,
            "train_end": self.train_end,
            "test_start": self.test_start,
            "test_end": self.test_end,
            "metrics": self.metrics,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "regime": self.regime,
            "is_stable": self.is_stable,
            "error": self.error,
        }


@dataclass
class WalkForwardResult:
    """Aggregated results from walk-forward validation."""
    config: WalkForwardConfig
    windows: List[WindowResult] = field(default_factory=list)
    start_time: float = 0.0
    end_time: float = 0.0
    status: ValidationStatus = ValidationStatus.PENDING

    @property
    def n_windows(self) -> int:
        return len(self.windows)

    @property
    def duration_seconds(self) -> float:
        if self.end_time > self.start_time:
            return self.end_time - self.start_time
        return 0.0

    def get_summary_metrics(self) -> Dict[str, Any]:
        """Compute aggregate statistics across all windows."""
        if not self.windows:
            return {}

        all_metrics: Dict[str, List[float]] = {}
        for w in self.windows:
            for k, v in w.metrics.items():
                if k not in all_metrics:
                    all_metrics[k] = []
                all_metrics[k].append(v)

        summary: Dict[str, Any] = {}
        for metric_name, values in all_metrics.items():
            arr = np.array(values)
            summary[f"{metric_name}_mean"] = float(np.mean(arr))
            summary[f"{metric_name}_std"] = float(np.std(arr))
            summary[f"{metric_name}_min"] = float(np.min(arr))
            summary[f"{metric_name}_max"] = float(np.max(arr))
            summary[f"{metric_name}_p25"] = float(np.percentile(arr, 25))
            summary[f"{metric_name}_p75"] = float(np.percentile(arr, 75))

        # Stability metrics
        stable_windows = sum(1 for w in self.windows if w.is_stable)
        summary["stability_ratio"] = stable_windows / len(self.windows)
        summary["n_windows"] = len(self.windows)
        summary["n_stable_windows"] = stable_windows
        summary["n_failed_windows"] = sum(1 for w in self.windows if w.error)

        return summary

    def get_regime_breakdown(self) -> Dict[str, Dict[str, float]]:
        """Break down performance by market regime."""
        regime_metrics: Dict[str, List[Dict[str, float]]] = {}
        for w in self.windows:
            if w.regime:
                if w.regime not in regime_metrics:
                    regime_metrics[w.regime] = []
                regime_metrics[w.regime].append(w.metrics)

        breakdown: Dict[str, Dict[str, float]] = {}
        for regime, metrics_list in regime_metrics.items():
            accuracies = [m.get("accuracy", 0) for m in metrics_list]
            sharpes = [m.get("sharpe_ratio", 0) for m in metrics_list]
            breakdown[regime] = {
                "n_windows": len(metrics_list),
                "accuracy_mean": float(np.mean(accuracies)) if accuracies else 0,
                "accuracy_std": float(np.std(accuracies)) if accuracies else 0,
                "sharpe_mean": float(np.mean(sharpes)) if sharpes else 0,
                "sharpe_std": float(np.std(sharpes)) if sharpes else 0,
            }

        return breakdown

    def is_overfit(self, threshold: float = 0.1) -> bool:
        """Detect potential overfitting by comparing train/test performance."""
        if len(self.windows) < 3:
            return False
        train_metrics = []
        test_metrics = []
        for w in self.windows:
            if "train_accuracy" in w.metrics and "accuracy" in w.metrics:
                train_metrics.append(w.metrics["train_accuracy"])
                test_metrics.append(w.metrics["accuracy"])

        if not train_metrics:
            return False

        mean_train = float(np.mean(train_metrics))
        mean_test = float(np.mean(test_metrics))
        gap = mean_train - mean_test

        return gap > threshold

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config": {
                "window_size": self.config.window_size,
                "test_size": self.config.test_size,
                "step_size": self.config.step_size,
                "n_windows": self.n_windows,
            },
            "summary": self.get_summary_metrics(),
            "regime_breakdown": self.get_regime_breakdown(),
            "is_overfit": self.is_overfit(),
            "duration_seconds": self.duration_seconds,
            "status": self.status.value,
            "windows": [w.to_dict() for w in self.windows],
        }


class WalkForwardValidator:
    """
    Walk-forward validation framework.

    Evaluates model performance across rolling time windows to provide
    realistic out-of-sample performance estimates and detect overfitting.

    Usage:
        validator = WalkForwardValidator(config=WalkForwardConfig())
        result = validator.validate(
            data=data_df,
            train_fn=train_func,
            predict_fn=predict_func,
            evaluate_fn=evaluate_func,
        )
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._config = WalkForwardConfig(**(config or {}))
        self._result: Optional[WalkForwardResult] = None

    @property
    def result(self) -> Optional[WalkForwardResult]:
        return self._result

    def validate(
        self,
        data: Any,  # DataFrame-like with time index
        train_fn: Callable,
        predict_fn: Callable,
        evaluate_fn: Callable,
        regime_fn: Optional[Callable] = None,
        progress_callback: Optional[Callable] = None,
    ) -> WalkForwardResult:
        """
        Run walk-forward validation.

        Args:
            data: Time-series data with integer index (0..N-1)
            train_fn: Callable(data[train_start:train_end]) -> model
            predict_fn: Callable(model, data[test_start:test_end]) -> predictions
            evaluate_fn: Callable(predictions, actuals) -> Dict[str, float]
            regime_fn: Optional Callable(data) -> str for regime classification
            progress_callback: Optional Callable(window_idx, n_windows)

        Returns:
            WalkForwardResult with per-window and aggregate metrics
        """
        n_total = len(data)
        cfg = self._config
        result = WalkForwardResult(config=cfg, start_time=time.time(), status=ValidationStatus.RUNNING)

        windows = self._generate_windows(n_total)
        if cfg.n_windows:
            windows = windows[:cfg.n_windows]

        for idx, (train_start, train_end, test_start, test_end) in enumerate(windows):
            try:
                train_data = data[train_start:train_end]
                test_data = data[test_start:test_end]

                if len(train_data) < cfg.min_train_size:
                    logger.debug(f"Window {idx}: insufficient train data ({len(train_data)} < {cfg.min_train_size}), skipping")
                    continue

                # Train
                model = train_fn(train_data)

                # Predict on test
                predictions = predict_fn(model, test_data)

                # Evaluate
                actuals = self._get_actuals(test_data)
                metrics = evaluate_fn(predictions, actuals)

                # Optional train accuracy for overfit detection
                if hasattr(model, "predict") and hasattr(model, "score"):
                    try:
                        train_preds = predict_fn(model, train_data)
                        train_actuals = self._get_actuals(train_data)
                        train_metrics = evaluate_fn(train_preds, train_actuals)
                        if "accuracy" in train_metrics:
                            metrics["train_accuracy"] = train_metrics["accuracy"]
                    except Exception:
                        pass

                # Regime
                regime = None
                if regime_fn:
                    try:
                        regime = regime_fn(test_data)
                    except Exception:
                        pass

                window_result = WindowResult(
                    window_idx=idx,
                    train_start=train_start,
                    train_end=train_end,
                    test_start=test_start,
                    test_end=test_end,
                    metrics=metrics,
                    n_train=len(train_data),
                    n_test=len(test_data),
                    regime=regime,
                    is_stable=True,
                )
                result.windows.append(window_result)

                if progress_callback:
                    progress_callback(idx, len(windows))

            except Exception as e:
                logger.error(f"Window {idx} failed: {e}")
                result.windows.append(WindowResult(
                    window_idx=idx,
                    train_start=train_start,
                    train_end=train_end,
                    test_start=test_start,
                    test_end=test_end,
                    metrics={},
                    n_train=0,
                    n_test=0,
                    is_stable=False,
                    error=str(e),
                ))

        result.end_time = time.time()
        result.status = ValidationStatus.COMPLETED
        self._result = result
        return result

    def _generate_windows(self, n_total: int) -> List[Tuple[int, int, int, int]]:
        """Generate train/test window indices."""
        cfg = self._config
        windows: List[Tuple[int, int, int, int]] = []
        start = 0

        while start + cfg.window_size + cfg.test_size <= n_total:
            train_start = start
            train_end = start + cfg.window_size
            test_start = train_end
            test_end = min(train_end + cfg.test_size, n_total)

            windows.append((train_start, train_end, test_start, test_end))
            start += cfg.step_size

        return windows

    def _get_actuals(self, test_data: Any) -> Any:
        """Extract actual outcomes from test data."""
        if hasattr(test_data, "iloc"):
            if "return" in test_data.columns:
                return test_data["return"].values
            if "target" in test_data.columns:
                return test_data["target"].values
        return test_data

    def get_status(self) -> Dict[str, Any]:
        if self._result:
            return self._result.to_dict()
        return {"status": "not_run"}

    def reset(self) -> None:
        self._result = None
