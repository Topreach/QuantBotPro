"""
Meta-Drift Monitor (L5)
=======================
Monitors the drift detection system itself (the "drift of the drift").
Detects when the EDM's own performance degrades, indicating the
underlying assumptions about strategy behavior are breaking down.

Operational Reality Check:
- ✅ Monitors EDM prediction accuracy over time
- ✅ Detects degradation in drift detection reliability
- ✅ Alerts when meta-drift exceeds thresholds
- ✅ Provides confidence scores for drift signals
"""

import logging
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class MetaDriftMonitor:
    """
    Monitors the drift detection system for degradation.

    The EDM (Expectation Drift Model) detects when strategy returns
    drift from expectations. Meta-drift detects when the EDM itself
    becomes unreliable - i.e., when its predictions of drift are
    no longer accurate.

    This creates a second-order feedback loop:
    - EDM detects strategy drift
    - Meta-drift detects EDM degradation
    - When meta-drift triggers, strategy selection falls back to
      simpler methods until EDM recalibrates
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}

        gov_config = config.get("governance", {}) if config else {}
        meta_config = gov_config.get("meta_drift", {})

        self.monitoring_window = meta_config.get("monitoring_window", 100)
        self.alert_threshold = meta_config.get("alert_threshold", 2.0)

        # Performance tracking
        self._prediction_history: deque = deque(maxlen=self.monitoring_window)
        self._accuracy_history: deque = deque(maxlen=self.monitoring_window)
        self._z_score_history: deque = deque(maxlen=self.monitoring_window)

        # State
        self._n_observations = 0
        self._n_correct_predictions = 0
        self._meta_drift_triggered = False
        self._last_alert_time: Optional[float] = None
        self._alert_cooldown_seconds = 3600  # 1 hour between alerts

        # Running statistics
        self._current_accuracy: float = 1.0
        self._baseline_accuracy: float = 1.0
        self._accuracy_z_score: float = 0.0

        logger.info("Meta-drift monitor initialized")

    def record_prediction(
        self,
        predicted_drift: float,
        actual_return: float,
        expected_return: float,
        drift_z_score: float,
    ) -> Dict[str, Any]:
        """
        Record a drift prediction and its outcome.

        Args:
            predicted_drift: The drift value predicted by EDM
            actual_return: The actual return observed
            expected_return: The expected return from conditional model
            drift_z_score: The Z-score of the drift signal

        Returns:
            Dict with meta-drift analysis
        """
        self._n_observations += 1

        # Determine if prediction was correct
        # A "correct" prediction means the sign of drift was right
        actual_drift = actual_return - expected_return
        was_correct = (predicted_drift * actual_drift) > 0

        if was_correct:
            self._n_correct_predictions += 1

        # Store in history
        self._prediction_history.append({
            "predicted_drift": predicted_drift,
            "actual_drift": actual_drift,
            "was_correct": was_correct,
            "drift_z_score": drift_z_score,
            "timestamp": int(time.time() * 1000),
        })

        self._accuracy_history.append(1.0 if was_correct else 0.0)
        self._z_score_history.append(drift_z_score)

        # Update statistics
        self._update_statistics()

        # Check for meta-drift
        meta_drift_result = self._check_meta_drift()

        return {
            "observation": self._n_observations,
            "was_correct": was_correct,
            "current_accuracy": round(self._current_accuracy, 4),
            "baseline_accuracy": round(self._baseline_accuracy, 4),
            "accuracy_z_score": round(self._accuracy_z_score, 4),
            "meta_drift_triggered": meta_drift_result["triggered"],
            "meta_drift_reason": meta_drift_result["reason"],
            "confidence": self.get_confidence(),
        }

    def _update_statistics(self):
        """Update running statistics."""
        if len(self._accuracy_history) < 30:
            return

        # Current accuracy (recent window)
        recent = list(self._accuracy_history)[-min(30, len(self._accuracy_history)):]
        self._current_accuracy = np.mean(recent)

        # Baseline accuracy (full history)
        if len(self._accuracy_history) >= 30:
            baseline = list(self._accuracy_history)[:-30]
            if baseline:
                self._baseline_accuracy = np.mean(baseline)
            else:
                self._baseline_accuracy = self._current_accuracy

        # Z-score of current accuracy vs baseline
        if len(self._accuracy_history) >= 60:
            baseline_values = list(self._accuracy_history)[:-30]
            if len(baseline_values) > 1:
                baseline_mean = np.mean(baseline_values)
                baseline_std = np.std(baseline_values)
                if baseline_std > 0:
                    self._accuracy_z_score = (
                        self._current_accuracy - baseline_mean
                    ) / baseline_std
                else:
                    self._accuracy_z_score = 0.0

    def _check_meta_drift(self) -> Dict[str, Any]:
        """
        Check if meta-drift has been detected.

        Meta-drift triggers when:
        1. Accuracy Z-score drops below threshold (significant degradation)
        2. Accuracy drops below 40% over 30 observations
        3. Consecutive incorrect predictions exceed 10
        """
        result = {
            "triggered": False,
            "reason": None,
            "severity": "INFO",
        }

        if len(self._accuracy_history) < 30:
            return result

        # Check 1: Z-score threshold
        if self._accuracy_z_score < -self.alert_threshold:
            result["triggered"] = True
            result["reason"] = (
                f"Accuracy Z-score {self._accuracy_z_score:.2f} "
                f"below threshold {-self.alert_threshold:.2f}"
            )
            result["severity"] = "HIGH"

        # Check 2: Absolute accuracy too low
        if self._current_accuracy < 0.40:
            result["triggered"] = True
            result["reason"] = (
                f"Current accuracy {self._current_accuracy:.2%} "
                f"below 40% threshold"
            )
            result["severity"] = "CRITICAL"

        # Check 3: Consecutive failures
        recent = list(self._prediction_history)[-min(10, len(self._prediction_history)):]
        consecutive_failures = 0
        for pred in reversed(recent):
            if not pred["was_correct"]:
                consecutive_failures += 1
            else:
                break

        if consecutive_failures >= 10:
            result["triggered"] = True
            result["reason"] = (
                f"{consecutive_failures} consecutive incorrect predictions"
            )
            result["severity"] = "HIGH"

        # Rate limit alerts
        if result["triggered"]:
            now = time.time()
            if self._last_alert_time and (now - self._last_alert_time) < self._alert_cooldown_seconds:
                result["triggered"] = False  # Suppress duplicate alerts
            else:
                self._last_alert_time = now
                self._meta_drift_triggered = True
                logger.warning(f"Meta-drift detected: {result['reason']}")

        return result

    def get_confidence(self) -> float:
        """
        Get the current confidence in EDM predictions.

        Returns:
            Confidence score between 0.0 (no confidence) and 1.0 (full confidence)
        """
        if self._n_observations < 30:
            return 0.5  # Not enough data, moderate confidence

        # Base confidence on accuracy
        base_confidence = self._current_accuracy

        # Reduce confidence if meta-drift is triggered
        if self._meta_drift_triggered:
            base_confidence *= 0.5

        # Reduce confidence if accuracy is volatile
        if len(self._accuracy_history) >= 20:
            recent_volatility = np.std(list(self._accuracy_history)[-20:])
            if recent_volatility > 0.2:
                base_confidence *= (1.0 - recent_volatility)

        return float(max(0.0, min(1.0, base_confidence)))

    def should_fallback(self) -> bool:
        """
        Determine if the system should fall back to simpler methods.

        Returns:
            True if EDM is unreliable and fallback is recommended
        """
        if self._n_observations < 30:
            return False

        return (
            self._meta_drift_triggered
            or self._current_accuracy < 0.45
            or self._accuracy_z_score < -self.alert_threshold * 1.5
        )

    def get_status(self) -> Dict[str, Any]:
        """Get current meta-drift monitor status."""
        return {
            "n_observations": self._n_observations,
            "n_correct": self._n_correct_predictions,
            "overall_accuracy": (
                self._n_correct_predictions / self._n_observations
                if self._n_observations > 0 else 0.0
            ),
            "current_accuracy": round(self._current_accuracy, 4),
            "baseline_accuracy": round(self._baseline_accuracy, 4),
            "accuracy_z_score": round(self._accuracy_z_score, 4),
            "meta_drift_triggered": self._meta_drift_triggered,
            "confidence": self.get_confidence(),
            "should_fallback": self.should_fallback(),
        }

    def reset(self):
        """Reset the monitor state."""
        self._prediction_history.clear()
        self._accuracy_history.clear()
        self._z_score_history.clear()
        self._n_observations = 0
        self._n_correct_predictions = 0
        self._meta_drift_triggered = False
        self._current_accuracy = 1.0
        self._baseline_accuracy = 1.0
        self._accuracy_z_score = 0.0
        self._last_alert_time = None
