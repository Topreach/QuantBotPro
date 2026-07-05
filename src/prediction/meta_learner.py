"""
Meta-Learner: Stacking ensemble that learns to optimally combine
base strategy predictions beyond simple weighted averaging.

This implements a second-stage model (Random Forest or Logistic Regression)
that takes strategy-level predictions as features and learns the optimal
blending function from historical outcomes.

Supports online learning via partial_fit() for incremental model updates
without full retraining, enabling real-time adaptation to market changes.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class MetaLearnerConfig:
    """Configuration for the MetaLearner."""

    min_samples: int = 50
    """Minimum samples before meta-learner makes predictions."""

    max_samples: int = 1000
    """Maximum training samples to keep (FIFO buffer)."""

    learning_rate: float = 0.01
    """Learning rate for online logistic regression."""

    regularization: float = 0.001
    """L2 regularization strength."""

    feature_window: int = 20
    """Window for computing rolling feature statistics."""

    retrain_interval: int = 100
    """Retrain the meta-model every N new samples."""

    use_random_forest: bool = True
    """If True, use RandomForest; otherwise use LogisticRegression."""


class MetaLearner:
    """Second-stage stacking ensemble that learns to combine strategy predictions.

    The meta-learner builds feature vectors from:
    - Per-strategy: signal_strength, confidence, weight, direction (4 features each)
    - Global: n_active, mean_confidence, std_confidence, consensus,
              market_volatility, volume_ratio, rsi_normalized (7 features)

    It blends the meta prediction with the base ensemble prediction using
    a dynamic weight that grows with sample count.

    Supports online learning via partial_fit() for incremental updates using
    SGDClassifier or PassiveAggressiveClassifier, enabling real-time adaptation.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self._config = MetaLearnerConfig(**(config or {}))
        self._feature_buffer: List[np.ndarray] = []  # X
        self._target_buffer: List[float] = []  # y: 1 if up, 0 if down
        self._n_samples = 0
        self._n_retrained = 0

        # Meta-model (lazy-initialized)
        self._model: Any = None
        self._online_model: Any = None  # Online SGD model for partial_fit
        self._feature_names: List[str] = []

        # Performance tracking
        self._predictions: List[Dict[str, Any]] = []
        self._accuracy: float = 0.0
        self._n_correct = 0
        self._n_total = 0

        # Strategy tracking
        self._strategy_names: List[str] = []

        # Online learning state
        self._online_buffer: deque = deque(maxlen=200)  # Recent (fv, target) pairs
        self._online_learning_rate: float = self._config.learning_rate
        self._classes_seen: Optional[np.ndarray] = None

        logger.info(
            "MetaLearner initialized (min_samples=%d, use_rf=%s)",
            self._config.min_samples,
            self._config.use_random_forest,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def record_outcome(
        self,
        strategy_directions: Dict[str, float],
        strategy_confidences: Dict[str, float],
        strategy_weights: Dict[str, float],
        actual_return: float,
        market_features: Dict[str, float],
    ) -> None:
        """Record a training example after the actual outcome is known.

        Args:
            strategy_directions: {name: direction (-1 to 1)}
            strategy_confidences: {name: confidence (0 to 1)}
            strategy_weights: {name: allocation weight}
            actual_return: The realized return
            market_features: Dict with keys like volatility, volume_ratio, rsi
        """
        # Build feature vector
        fv = self._build_feature_vector(
            strategy_directions, strategy_confidences, strategy_weights, market_features
        )
        if fv is None:
            return

        # Target: 1 if price went up, 0 if down
        target = 1.0 if actual_return > 0 else 0.0

        self._feature_buffer.append(fv)
        self._target_buffer.append(target)

        # Trim buffer to max_samples
        if len(self._feature_buffer) > self._config.max_samples:
            self._feature_buffer.pop(0)
            self._target_buffer.pop(0)

        self._n_samples += 1

        # Online update: incrementally update the online model
        if self._online_model is not None:
            self._partial_fit_step(fv, target)

        # Retrain periodically (full batch retrain)
        if self._n_samples % self._config.retrain_interval == 0 and self._n_samples >= self._config.min_samples:
            self._train()

    def predict(
        self,
        strategy_directions: Dict[str, float],
        strategy_confidences: Dict[str, float],
        strategy_weights: Dict[str, float],
        base_probability_up: float,
        market_features: Dict[str, float],
    ) -> Dict[str, Any]:
        """Generate a meta-learned prediction.

        Args:
            strategy_directions: {name: direction (-1 to 1)}
            strategy_confidences: {name: confidence (0 to 1)}
            strategy_weights: {name: allocation weight}
            base_probability_up: The base ensemble probability_up
            market_features: Dict with keys like volatility, volume_ratio, rsi

        Returns:
            Dict with keys:
                - meta_probability_up: blended probability
                - meta_weight: how much weight given to meta vs base
                - meta_confidence: confidence in the meta prediction
                - n_samples: number of training samples seen
        """
        result: Dict[str, Any] = {
            "meta_probability_up": base_probability_up,
            "meta_weight": 0.0,
            "meta_confidence": 0.0,
            "n_samples": self._n_samples,
        }

        # Not enough data yet — fall through to base prediction
        if self._n_samples < self._config.min_samples or self._model is None:
            return result

        # Build feature vector
        fv = self._build_feature_vector(
            strategy_directions, strategy_confidences, strategy_weights, market_features
        )
        if fv is None:
            return result

        # Get meta prediction
        meta_prob = self._predict_proba(fv)
        if meta_prob is None:
            return result

        # Dynamic blending weight: grows with sample count
        meta_weight = min(0.5, self._n_samples / (self._n_samples + 100))

        # Blend: base * (1 - meta_weight) + meta * meta_weight
        blended_prob = base_probability_up * (1.0 - meta_weight) + meta_prob * meta_weight

        # Meta confidence: how confident the meta-model is
        meta_confidence = abs(meta_prob - 0.5) * 2.0  # 0 to 1

        result["meta_probability_up"] = blended_prob
        result["meta_weight"] = meta_weight
        result["meta_confidence"] = meta_confidence

        # Store for accuracy tracking
        self._predictions.append({
            "timestamp": time.time(),
            "meta_prob": meta_prob,
            "blended_prob": blended_prob,
            "meta_weight": meta_weight,
        })
        if len(self._predictions) > 1000:
            self._predictions.pop(0)

        return result

    def record_actual_outcome(self, blended_prob: float, actual_return: float) -> None:
        """Record whether the meta-blended prediction was correct.

        Args:
            blended_prob: The blended probability_up from predict()
            actual_return: The realized return
        """
        self._n_total += 1
        was_correct = (blended_prob > 0.5 and actual_return > 0) or (blended_prob <= 0.5 and actual_return <= 0)
        if was_correct:
            self._n_correct += 1
        self._accuracy = self._n_correct / max(1, self._n_total)

    def get_accuracy(self) -> float:
        """Get the meta-learner's prediction accuracy."""
        return self._accuracy

    # ------------------------------------------------------------------
    # Online Learning API
    # ------------------------------------------------------------------

    def partial_fit(
        self,
        strategy_directions: Dict[str, float],
        strategy_confidences: Dict[str, float],
        strategy_weights: Dict[str, float],
        actual_return: float,
        market_features: Dict[str, float],
    ) -> None:
        """
        Incrementally update the online model with a single new example.

        This is a convenience wrapper around record_outcome() that also
        ensures the online model is initialized. Use this for real-time
        streaming updates where you want immediate model adaptation.

        Args:
            strategy_directions: {name: direction (-1 to 1)}
            strategy_confidences: {name: confidence (0 to 1)}
            strategy_weights: {name: allocation weight}
            actual_return: The realized return
            market_features: Dict with keys like volatility, volume_ratio, rsi
        """
        # Initialize online model if needed
        if self._online_model is None and self._n_samples >= self._config.min_samples:
            self._init_online_model()

        # Record outcome (which also calls _partial_fit_step internally)
        self.record_outcome(
            strategy_directions, strategy_confidences,
            strategy_weights, actual_return, market_features,
        )

    def update(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> None:
        """
        Perform a batch update of the online model with multiple examples.

        This is useful when you have a batch of new training data and want
        to update the model without a full retrain.

        Args:
            X: Feature matrix of shape (n_samples, n_features)
            y: Target vector of shape (n_samples,) with values 0 or 1
        """
        if self._online_model is None:
            self._init_online_model()
            if self._online_model is None:
                logger.warning("Could not initialize online model for update")
                return

        try:
            self._classes_seen = np.array([0, 1])
            self._online_model.partial_fit(X, y, classes=self._classes_seen)

            # Also add to buffer for future full retraining
            for i in range(len(X)):
                self._online_buffer.append((X[i], y[i]))

            logger.debug("Online model updated with %d samples", len(X))
        except Exception as e:
            logger.warning(f"Online model update failed: {e}")

    def get_online_status(self) -> Dict[str, Any]:
        """Get status of the online learning model."""
        return {
            "online_model_ready": self._online_model is not None,
            "online_buffer_size": len(self._online_buffer),
            "online_learning_rate": self._online_learning_rate,
            "has_partial_fit": hasattr(self._online_model, "partial_fit") if self._online_model else False,
        }

    def _init_online_model(self) -> None:
        """Initialize the online SGD model for incremental learning."""
        try:
            from sklearn.linear_model import SGDClassifier

            self._online_model = SGDClassifier(
                loss="log_loss",
                penalty="l2",
                alpha=self._config.regularization,
                learning_rate="adaptive",
                eta0=self._online_learning_rate,
                max_iter=1,  # Single pass per partial_fit call
                tol=None,  # Don't stop early
                random_state=42,
                warm_start=True,
            )
            self._classes_seen = np.array([0, 1])
            logger.info("Online SGD model initialized for incremental learning")
        except ImportError:
            logger.warning(
                "sklearn not available for online learning, "
                "falling back to batch-only mode"
            )
            self._online_model = None

    def _partial_fit_step(self, fv: np.ndarray, target: float) -> None:
        """
        Perform a single online learning step.

        Args:
            fv: Feature vector for this example
            target: Target value (0 or 1)
        """
        if self._online_model is None:
            return

        try:
            fv_2d = fv.reshape(1, -1)
            target_arr = np.array([target])
            self._online_model.partial_fit(fv_2d, target_arr, classes=self._classes_seen)
            self._online_buffer.append((fv, target))
        except Exception as e:
            logger.debug(f"Online partial_fit step failed: {e}")

    def _predict_online(self, fv: np.ndarray) -> Optional[float]:
        """
        Get probability prediction from the online model.

        Args:
            fv: Feature vector

        Returns:
            Probability of up move, or None if model not available
        """
        if self._online_model is None:
            return None

        try:
            fv_2d = fv.reshape(1, -1)
            proba = self._online_model.predict_proba(fv_2d)
            if proba.shape[1] == 2:
                return float(proba[0, 1])
            elif proba.shape[1] == 1:
                return float(proba[0, 0])
            return None
        except Exception as e:
            logger.debug(f"Online predict_proba failed: {e}")
            return None

    def get_status(self) -> Dict[str, Any]:
        """Return monitoring status."""
        return {
            "n_samples": self._n_samples,
            "n_retrained": self._n_retrained,
            "min_samples": self._config.min_samples,
            "accuracy": self._accuracy,
            "n_total": self._n_total,
            "n_correct": self._n_correct,
            "model_type": "RandomForest" if self._config.use_random_forest else "LogisticRegression",
            "model_ready": self._model is not None,
            "online_model_ready": self._online_model is not None,
            "online_buffer_size": len(self._online_buffer),
            "n_features": len(self._feature_names),
            "feature_names": self._feature_names,
        }

    def reset(self) -> None:
        """Reset all learned state."""
        self._feature_buffer.clear()
        self._target_buffer.clear()
        self._n_samples = 0
        self._n_retrained = 0
        self._model = None
        self._online_model = None
        self._online_buffer.clear()
        self._classes_seen = None
        self._predictions.clear()
        self._accuracy = 0.0
        self._n_correct = 0
        self._n_total = 0
        logger.info("MetaLearner reset")

    # ------------------------------------------------------------------
    # Internal: Feature Engineering
    # ------------------------------------------------------------------

    def _build_feature_vector(
        self,
        strategy_directions: Dict[str, float],
        strategy_confidences: Dict[str, float],
        strategy_weights: Dict[str, float],
        market_features: Dict[str, float],
    ) -> Optional[np.ndarray]:
        """Build a flat feature vector from strategy signals and market context.

        Per-strategy features (4 per strategy):
            signal_strength = direction * confidence
            confidence
            weight
            direction

        Global features (7):
            n_active, mean_confidence, std_confidence, consensus,
            market_volatility, volume_ratio, rsi_normalized
        """
        self._strategy_names = sorted(strategy_directions.keys())
        if not self._strategy_names:
            return None

        features: List[float] = []

        # Per-strategy features
        for name in self._strategy_names:
            direction = strategy_directions.get(name, 0.0)
            confidence = strategy_confidences.get(name, 0.0)
            weight = strategy_weights.get(name, 0.0)
            signal_strength = direction * confidence

            features.extend([signal_strength, confidence, weight, direction])

        # Global features
        confidences = list(strategy_confidences.values())
        directions = list(strategy_directions.values())
        n_active = len(self._strategy_names)
        mean_conf = float(np.mean(confidences)) if confidences else 0.0
        std_conf = float(np.std(confidences)) if len(confidences) > 1 else 0.0

        # Consensus: fraction of strategies agreeing on direction
        up_count = sum(1 for d in directions if d > 0)
        down_count = sum(1 for d in directions if d < 0)
        consensus = max(up_count, down_count) / max(n_active, 1)

        market_volatility = market_features.get("volatility", 0.02)
        volume_ratio = market_features.get("volume_ratio", 1.0)
        rsi_normalized = market_features.get("rsi", 50.0) / 100.0  # 0 to 1

        features.extend([
            float(n_active),
            mean_conf,
            std_conf,
            consensus,
            market_volatility,
            volume_ratio,
            rsi_normalized,
        ])

        # Store feature names on first build
        if not self._feature_names:
            self._feature_names = self._build_feature_names()

        return np.array(features, dtype=np.float32)

    def _build_feature_names(self) -> List[str]:
        """Generate human-readable feature names."""
        names: List[str] = []
        for name in self._strategy_names:
            names.extend([
                f"{name}_signal_strength",
                f"{name}_confidence",
                f"{name}_weight",
                f"{name}_direction",
            ])
        names.extend([
            "global_n_active",
            "global_mean_confidence",
            "global_std_confidence",
            "global_consensus",
            "global_market_volatility",
            "global_volume_ratio",
            "global_rsi_normalized",
        ])
        return names

    # ------------------------------------------------------------------
    # Internal: Model Training
    # ------------------------------------------------------------------

    def _train(self) -> None:
        """Train the meta-model on accumulated data."""
        if len(self._feature_buffer) < self._config.min_samples:
            return

        X = np.array(self._feature_buffer)
        y = np.array(self._target_buffer)

        try:
            if self._config.use_random_forest:
                self._train_random_forest(X, y)
            else:
                self._train_logistic_regression(X, y)

            self._n_retrained += 1
            logger.info(
                "MetaLearner retrained (#%d) on %d samples",
                self._n_retrained,
                len(X),
            )
        except Exception as e:
            logger.warning(f"MetaLearner training failed: {e}")

    def _train_logistic_regression(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train a logistic regression model with L2 regularization."""
        try:
            from sklearn.linear_model import LogisticRegression

            self._model = LogisticRegression(
                C=1.0 / (self._config.regularization + 1e-10),
                penalty="l2",
                solver="lbfgs",
                max_iter=1000,
                random_state=42,
            )
            self._model.fit(X, y)
        except ImportError:
            logger.warning("sklearn not available, falling back to simple averaging")
            self._model = None

    def _train_random_forest(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train a Random Forest classifier."""
        try:
            from sklearn.ensemble import RandomForestClassifier

            n_estimators = min(100, max(10, len(X) // 5))
            self._model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max(3, min(10, len(self._feature_names) // 2)),
                min_samples_leaf=max(2, len(X) // 50),
                random_state=42,
                n_jobs=-1,
            )
            self._model.fit(X, y)
        except ImportError:
            logger.warning("sklearn not available, falling back to simple averaging")
            self._model = None

    def _predict_proba(self, fv: np.ndarray) -> Optional[float]:
        """Get probability of up move from the trained model."""
        if self._model is None:
            return None

        try:
            fv_2d = fv.reshape(1, -1)
            proba = self._model.predict_proba(fv_2d)

            # Model may have 1 or 2 classes
            if proba.shape[1] == 2:
                return float(proba[0, 1])  # probability of class 1 (up)
            elif proba.shape[1] == 1:
                return float(proba[0, 0])
            return None
        except Exception as e:
            logger.debug(f"MetaLearner predict_proba failed: {e}")
            return None
