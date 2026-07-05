"""
High-level regime classifier orchestrating Bayesian GMM, structural breaks,
and market context for robust regime identification.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional, Tuple, TypedDict
from dataclasses import dataclass, field
from enum import Enum

from src.regime.bayesian_gmm import BayesianGMM
from src.regime.structural_breaks import StructuralBreakDetector
from src.monitoring.structured_logger import StructuredLogger

logger = StructuredLogger().get_logger(__name__)


class RegimeType(Enum):
    """Identified market regime types."""
    HIGH_VOLATILITY = "high_volatility"
    LOW_VOLATILITY = "low_volatility"
    TRENDING_UP = "trending_up"
    TRENDING_DOWN = "trending_down"
    MEAN_REVERTING = "mean_reverting"
    BREAKDOWN = "breakdown"
    UNCERTAIN = "uncertain"


@dataclass
class RegimeResult:
    """Result of a regime classification."""
    regime: RegimeType
    probability: float
    confidence: float
    uncertainty: float
    is_structural_break: bool
    features: Dict[str, float] = field(default_factory=dict)
    details: Dict[str, Any] = field(default_factory=dict)


class RegimeHistoryEntry(TypedDict):
    regime: str
    probability: float
    confidence: float
    uncertainty: float
    is_structural_break: bool


class RegimeClassifierStatus(TypedDict):
    gmm_trained: bool
    total_classifications: int
    current_regime: Optional[str]
    current_confidence: float
    transition_count: int
    transition_rate: float
    is_stable: bool


class RegimeClassifier:
    """
    Orchestrates multiple regime detection methods for robust classification.
    Combines Bayesian GMM, structural break detection, and market context.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._config = config or {}
        gmm_config = self._config.get("gmm_config")
        if gmm_config is not None:
            self._gmm = BayesianGMM(config=gmm_config)
        else:
            self._gmm = BayesianGMM()
        break_config = self._config.get("break_config")
        if break_config is not None:
            self._break_detector = StructuralBreakDetector(config=break_config)
        else:
            self._break_detector = StructuralBreakDetector()
        self._gmm_trained = False
        self._classification_history: List[RegimeResult] = []
        self._max_history = self._config.get("max_history", 10000)
        self._regime_volatility: Dict[str, float] = {}
        self._regime_transition_count = 0
        self._last_regime: Optional[RegimeType] = None

    def train(self, features: pd.DataFrame) -> "RegimeClassifier":
        """Train the GMM component on historical features."""
        self._gmm.fit(features)
        self._gmm_trained = True
        logger.info("Regime classifier GMM trained", extra={"features": list(features.columns)})
        return self

    def classify(
        self,
        features: pd.DataFrame,
        price: Optional[float] = None,
        volatility: Optional[float] = None,
        volume: Optional[float] = None,
    ) -> RegimeResult:
        """
        Classify the current market regime using all available detectors.
        """
        if not self._gmm_trained:
            return RegimeResult(
                regime=RegimeType.UNCERTAIN,
                probability=0.0,
                confidence=0.0,
                uncertainty=1.0,
                is_structural_break=False,
            )

        # 1. GMM-based regime probabilities
        gmm_probs = self._gmm.predict_proba(features)
        gmm_regime = self._gmm.predict(features)
        gmm_uncertainty = self._gmm.predict_uncertainty(features)

        # 2. Structural break detection
        break_result = None
        if price is not None and volatility is not None and volume is not None:
            break_result = self._break_detector.update(price, volatility, volume)
            self._break_detector.retrospective_analysis(
                np.array([price]) if isinstance(price, (int, float)) else price
            )

        is_structural_break = (
            break_result is not None and break_result.get("is_break", False)
        ) if break_result else False

        # 3. Map GMM regime to RegimeType
        regime_type, confidence = self._map_regime(
            gmm_regime.iloc[0] if hasattr(gmm_regime, 'iloc') else gmm_regime,
            gmm_probs,
            features,
        )

        # 4. Adjust for structural breaks
        if is_structural_break:
            regime_type = RegimeType.BREAKDOWN
            confidence = min(confidence, 0.5)

        # 5. Extract feature-based metrics
        feature_metrics = self._extract_feature_metrics(features)

        uncertainty = float(gmm_uncertainty.iloc[0]) if hasattr(gmm_uncertainty, 'iloc') else float(gmm_uncertainty)

        result = RegimeResult(
            regime=regime_type,
            probability=float(gmm_probs.iloc[0].max()) if hasattr(gmm_probs, 'iloc') else float(np.max(gmm_probs)),
            confidence=confidence,
            uncertainty=uncertainty,
            is_structural_break=is_structural_break,
            features=feature_metrics,
            details={
                "gmm_regime": int(gmm_regime.iloc[0]) if hasattr(gmm_regime, 'iloc') else int(gmm_regime),
                "gmm_probabilities": gmm_probs.iloc[0].to_dict() if hasattr(gmm_probs, 'iloc') else {},
                "structural_break": break_result,
                "regime_characteristics": self._gmm.get_regime_characteristics(),
            },
        )

        # Track transitions
        if self._last_regime is not None and self._last_regime != regime_type:
            self._regime_transition_count += 1
        self._last_regime = regime_type

        self._classification_history.append(result)
        if len(self._classification_history) > self._max_history:
            self._classification_history.pop(0)

        return result

    def classify_batch(self, features: pd.DataFrame) -> List[RegimeResult]:
        """Classify regimes for a batch of feature data."""
        results = []
        for idx in range(len(features)):
            row = features.iloc[[idx]]
            result = self.classify(row)
            results.append(result)
        return results

    def _map_regime(
        self,
        gmm_label: int,
        gmm_probs: pd.DataFrame,
        features: pd.DataFrame,
    ) -> Tuple[RegimeType, float]:
        """Map GMM cluster label to meaningful regime type."""
        try:
            characteristics = self._gmm.get_regime_characteristics()
            regime_info = characteristics.get(str(gmm_label), {})

            vol = regime_info.get("volatility", 0.0)
            ret = regime_info.get("return", 0.0)
            prob = float(gmm_probs.iloc[0, gmm_label]) if hasattr(gmm_probs, 'iloc') else 0.0

            # Determine regime based on characteristics
            if vol > 0.02:  # High volatility threshold
                if ret > 0:
                    regime = RegimeType.HIGH_VOLATILITY
                else:
                    regime = RegimeType.HIGH_VOLATILITY
            elif vol < 0.005:  # Low volatility
                if abs(ret) < 0.001:
                    regime = RegimeType.MEAN_REVERTING
                elif ret > 0:
                    regime = RegimeType.LOW_VOLATILITY
                else:
                    regime = RegimeType.LOW_VOLATILITY
            else:  # Moderate volatility
                if ret > 0.002:
                    regime = RegimeType.TRENDING_UP
                elif ret < -0.002:
                    regime = RegimeType.TRENDING_DOWN
                else:
                    regime = RegimeType.MEAN_REVERTING

            # Confidence based on probability and separation
            confidence = prob * (1.0 - min(vol / 0.05, 0.5))

            return regime, confidence
        except Exception as e:
            logger.warning("Regime mapping failed", extra={"error": str(e)})
            return RegimeType.UNCERTAIN, 0.0

    def _extract_feature_metrics(self, features: pd.DataFrame) -> Dict[str, float]:
        """Extract key metrics from features for context."""
        metrics = {}
        numeric_cols = features.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            val = features[col].iloc[0] if len(features) > 0 else 0
            if isinstance(val, (int, float, np.floating, np.integer)):
                metrics[col] = float(val)

        return metrics

    def get_regime_characteristics(self) -> Dict[str, Dict[str, float]]:
        """Get characteristics of each identified regime."""
        return self._gmm.get_regime_characteristics()

    def get_regime_history(self, limit: int = 100) -> List[RegimeHistoryEntry]:
        """Get recent regime classification history."""
        recent = self._classification_history[-limit:]
        return [
            {
                "regime": r.regime.value,
                "probability": r.probability,
                "confidence": r.confidence,
                "uncertainty": r.uncertainty,
                "is_structural_break": r.is_structural_break,
            }
            for r in recent
        ]

    def get_transition_rate(self, window: int = 100) -> float:
        """Get regime transition rate over recent window."""
        recent = self._classification_history[-window:]
        if len(recent) < 2:
            return 0.0

        transitions = sum(
            1 for i in range(1, len(recent))
            if recent[i].regime != recent[i - 1].regime
        )
        return transitions / (len(recent) - 1)

    def get_current_regime(self) -> Optional[RegimeResult]:
        """Get the most recent regime classification."""
        if self._classification_history:
            return self._classification_history[-1]
        return None

    def is_regime_stable(self, window: int = 20) -> bool:
        """Check if the regime has been stable over the recent window."""
        recent = self._classification_history[-window:]
        if len(recent) < window:
            return False

        current = recent[-1].regime
        same_regime = sum(1 for r in recent if r.regime == current)
        return same_regime / window > 0.7

    def get_status(self) -> RegimeClassifierStatus:
        """Get classifier status."""
        current = self.get_current_regime()
        return {
            "gmm_trained": self._gmm_trained,
            "total_classifications": len(self._classification_history),
            "current_regime": current.regime.value if current else None,
            "current_confidence": current.confidence if current else 0.0,
            "transition_count": self._regime_transition_count,
            "transition_rate": self.get_transition_rate(),
            "is_stable": self.is_regime_stable() if self._classification_history else False,
        }

    def reset(self):
        """Reset the classifier state."""
        gmm_config = self._config.get("gmm_config")
        if gmm_config is not None:
            self._gmm = BayesianGMM(config=gmm_config)
        else:
            self._gmm = BayesianGMM()
        break_config = self._config.get("break_config")
        if break_config is not None:
            self._break_detector = StructuralBreakDetector(config=break_config)
        else:
            self._break_detector = StructuralBreakDetector()
        self._gmm_trained = False
        self._classification_history.clear()
        self._regime_transition_count = 0
        self._last_regime = None
        logger.info("Regime classifier reset")
