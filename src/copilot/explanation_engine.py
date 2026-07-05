"""
Explanation Engine
==================
SHAP-based feature attribution engine that explains why trading signals
are generated. Uses AlphaFactory's factor contributions as SHAP-like
feature importance scores.

Key Concepts:
- FeatureAttribution: A single factor's contribution to a signal
- PredictionExplanation: Complete explanation for a signal decision
- ExplanationEngine: Generates explanations from AlphaFactory signals
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np

from alpha_research.alpha_factory import AlphaFactory, AlphaSignal

logger = logging.getLogger(__name__)

# Category mapping for factor types
FACTOR_CATEGORY_MAP: Dict[str, str] = {
    "momentum": "momentum",
    "mean_reversion": "momentum",
    "volatility": "volatility",
    "volume": "liquidity",
    "correlation": "cross_asset",
    "regime": "macro",
    "cross_asset": "cross_asset",
}

# Human-readable descriptions for common factors
FACTOR_DESCRIPTIONS: Dict[str, str] = {
    "momentum_1m": "1-month price momentum",
    "momentum_3m": "3-month price momentum",
    "momentum_6m": "6-month price momentum",
    "momentum_12m": "12-month price momentum",
    "mean_rev_5d": "5-day mean reversion",
    "mean_rev_10d": "10-day mean reversion",
    "bollinger_squeeze": "Bollinger Band squeeze (volatility contraction)",
    "volatility_20d": "20-day realized volatility",
    "volatility_of_vol": "Volatility of volatility",
    "skewness_20d": "20-day return skewness",
    "volume_ratio": "Volume relative to 20-day average",
    "dollar_volume": "Dollar volume trend",
    "volume_std": "Volume standard deviation",
    "btc_correlation": "Correlation with Bitcoin",
    "eth_correlation": "Correlation with Ethereum",
    "regime_stability": "Market regime stability",
    "regime_transition": "Regime transition probability",
    "dxy_sensitivity": "Sensitivity to US Dollar Index",
    "gold_ratio": "Price ratio to gold",
}


@dataclass
class FeatureAttribution:
    """A single factor's contribution to a trading signal."""

    feature_name: str
    importance: float  # SHAP-like value, positive = bullish contribution
    direction: str  # "bullish" or "bearish"
    category: str  # momentum, volatility, liquidity, cross_asset, macro
    description: str  # Human-readable description

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "importance": self.importance,
            "direction": self.direction,
            "category": self.category,
            "description": self.description,
        }


@dataclass
class PredictionExplanation:
    """Complete explanation for a trading signal decision."""

    symbol: str
    signal: str  # strong_buy, buy, neutral, sell, strong_sell
    signal_value: float  # -1 to +1
    confidence: float  # 0 to 1
    expected_return: Optional[float]
    timeframe: str
    top_features: List[FeatureAttribution]  # Top 5-10 features
    regime_context: Optional[Dict[str, Any]]
    similar_setups: Dict[str, Any]  # Historical win rate for similar conditions
    timestamp: datetime

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "signal": self.signal,
            "signal_value": self.signal_value,
            "confidence": self.confidence,
            "expected_return": self.expected_return,
            "timeframe": self.timeframe,
            "top_features": [f.to_dict() for f in self.top_features],
            "regime_context": self.regime_context or {},
            "similar_setups": self.similar_setups,
            "timestamp": self.timestamp.isoformat(),
        }


class ExplanationEngine:
    """
    Generates human-readable explanations for trading signals using
    factor contribution analysis (SHAP-like approximation).

    The engine takes AlphaFactory signals and decomposes them into
    per-factor attributions, providing context about which factors
    drove the decision and by how much.
    """

    def __init__(self, alpha_factory: Optional[AlphaFactory] = None, config: Optional[Dict[str, Any]] = None):
        self._alpha_factory = alpha_factory
        self._explanations: List[PredictionExplanation] = []
        self._max_explanations = 10000
        self.config = config or {}
        logger.info("ExplanationEngine initialized")

    def set_alpha_factory(self, alpha_factory: AlphaFactory) -> None:
        """Set or update the alpha factory reference."""
        self._alpha_factory = alpha_factory

    def explain_signal(
        self,
        signal: AlphaSignal,
        alternative_data: Optional[Dict[str, Any]] = None,
        regime: Optional[Dict[str, Any]] = None,
    ) -> PredictionExplanation:
        """
        Generate a full explanation for a given AlphaSignal.

        Args:
            signal: The AlphaSignal to explain
            alternative_data: Optional alternative data context
            regime: Optional regime context

        Returns:
            A PredictionExplanation with feature attributions and context
        """
        # Build feature attributions from factor contributions
        feature_attributions = self._compute_feature_attributions(signal)

        # Sort by absolute importance, take top 10
        feature_attributions.sort(key=lambda x: abs(x.importance), reverse=True)
        top_features = feature_attributions[:10]

        # Determine signal label
        signal_label = self._signal_to_label(signal.signal_value, signal.confidence)

        # Determine timeframe
        timeframe = self._estimate_timeframe(signal)

        # Compute similar setups (historical win rate)
        similar_setups = self._compute_similar_setups(signal)

        # Build regime context
        regime_context = self._build_regime_context(signal, regime)

        explanation = PredictionExplanation(
            symbol=signal.symbol,
            signal=signal_label,
            signal_value=signal.signal_value,
            confidence=signal.confidence,
            expected_return=signal.expected_return,
            timeframe=timeframe,
            top_features=top_features,
            regime_context=regime_context,
            similar_setups=similar_setups,
            timestamp=datetime.utcnow(),
        )

        self._explanations.append(explanation)
        self._trim_explanations()

        return explanation

    def explain_from_factory(
        self,
        symbol: str,
        alternative_data: Optional[Dict[str, Any]] = None,
        regime: Optional[Dict[str, Any]] = None,
    ) -> Optional[PredictionExplanation]:
        """
        Generate explanation using the latest signal from AlphaFactory.

        Args:
            symbol: The symbol to explain
            alternative_data: Optional alternative data context
            regime: Optional regime context

        Returns:
            PredictionExplanation or None if no signal available
        """
        if not self._alpha_factory:
            logger.warning("AlphaFactory not set, cannot generate explanation")
            return None

        # Find the latest signal for this symbol
        latest_signal = None
        for sig in reversed(self._alpha_factory._signals):
            if sig.symbol == symbol:
                latest_signal = sig
                break

        if latest_signal is None:
            logger.warning("No signal found for symbol %s", symbol)
            return None

        return self.explain_signal(latest_signal, alternative_data, regime)

    def _compute_feature_attributions(
        self, signal: AlphaSignal
    ) -> List[FeatureAttribution]:
        """Convert factor contributions to feature attributions."""
        attributions: List[FeatureAttribution] = []

        for factor_name, contribution in signal.factor_contributions.items():
            # Determine category from factor name prefix
            category = self._categorize_factor(factor_name)

            # Direction based on contribution sign
            direction = "bullish" if contribution >= 0 else "bearish"

            # Get human-readable description
            description = FACTOR_DESCRIPTIONS.get(
                factor_name, f"{factor_name} factor"
            )

            attributions.append(
                FeatureAttribution(
                    feature_name=factor_name,
                    importance=contribution,
                    direction=direction,
                    category=category,
                    description=description,
                )
            )

        return attributions

    def _categorize_factor(self, factor_name: str) -> str:
        """Categorize a factor name into a high-level category."""
        for prefix, category in FACTOR_CATEGORY_MAP.items():
            if factor_name.startswith(prefix):
                return category
        return "other"

    def _signal_to_label(self, signal_value: float, confidence: float) -> str:
        """Convert numeric signal to human-readable label."""
        adjusted = signal_value * confidence
        if adjusted > 0.5:
            return "strong_buy"
        elif adjusted > 0.15:
            return "buy"
        elif adjusted < -0.5:
            return "strong_sell"
        elif adjusted < -0.15:
            return "sell"
        return "neutral"

    def _estimate_timeframe(self, signal: AlphaSignal) -> str:
        """Estimate the expected timeframe for this signal."""
        # Default to medium-term
        return "medium_term"

    def _build_regime_context(
        self,
        signal: AlphaSignal,
        regime: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Build regime context for the explanation."""
        if regime:
            return {
                "regime": regime.get("regime", "unknown"),
                "confidence": regime.get("confidence", 0.0),
                "stability": regime.get("stability", 0.0),
            }

        if signal.regime_context:
            return {
                "regime": signal.regime_context,
                "confidence": None,
                "stability": None,
            }

        return None

    def _compute_similar_setups(
        self, signal: AlphaSignal
    ) -> Dict[str, Any]:
        """
        Compute historical win rate for similar setups.
        Uses factor contribution patterns to find similar historical signals.
        """
        if not self._alpha_factory:
            return {
                "n_similar": 0,
                "win_rate": None,
                "avg_return": None,
            }

        # Get historical signals for the same symbol
        historical = [
            s
            for s in self._alpha_factory._signals
            if s.symbol == signal.symbol and s is not signal
        ]

        if len(historical) < 5:
            return {
                "n_similar": 0,
                "win_rate": None,
                "avg_return": None,
            }

        # Find signals with similar factor contribution patterns
        current_factors = set(signal.factor_contributions.keys())
        similar = []

        for hist_sig in historical[-200:]:  # Last 200 signals
            hist_factors = set(hist_sig.factor_contributions.keys())
            overlap = current_factors & hist_factors
            if len(overlap) < 3:
                continue

            # Compute cosine similarity of factor contributions
            common = list(overlap)
            vec1 = np.array([signal.factor_contributions.get(f, 0) for f in common])
            vec2 = np.array([hist_sig.factor_contributions.get(f, 0) for f in common])

            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            if norm1 > 0 and norm2 > 0:
                similarity = float(np.dot(vec1, vec2) / (norm1 * norm2))
                if similarity > 0.7:  # Threshold for "similar"
                    similar.append(
                        {
                            "signal": hist_sig,
                            "similarity": similarity,
                        }
                    )

        if not similar:
            return {
                "n_similar": 0,
                "win_rate": None,
                "avg_return": None,
            }

        # Compute win rate from similar setups
        wins = sum(
            1
            for s in similar
            if s["signal"].signal_value > 0 and s["signal"].expected_return
            and s["signal"].expected_return > 0
        )
        losses = sum(
            1
            for s in similar
            if s["signal"].signal_value > 0 and s["signal"].expected_return
            and s["signal"].expected_return <= 0
        )

        total = wins + losses
        win_rate = wins / total if total > 0 else None

        returns = [
            s["signal"].expected_return
            for s in similar
            if s["signal"].expected_return is not None
        ]
        avg_return = float(np.mean(returns)) if returns else None

        return {
            "n_similar": len(similar),
            "win_rate": win_rate,
            "avg_return": avg_return,
        }

    def get_recent_explanations(
        self, symbol: Optional[str] = None, limit: int = 10
    ) -> List[PredictionExplanation]:
        """Get recent explanations, optionally filtered by symbol."""
        if symbol:
            filtered = [e for e in self._explanations if e.symbol == symbol]
        else:
            filtered = list(self._explanations)

        return filtered[-limit:]

    def get_status(self) -> Dict[str, Any]:
        """Get engine status."""
        return {
            "total_explanations": len(self._explanations),
            "has_alpha_factory": self._alpha_factory is not None,
        }

    def reset(self) -> None:
        """Reset all stored explanations."""
        self._explanations.clear()

    def _trim_explanations(self) -> None:
        """Trim explanation storage to max_explanations."""
        while len(self._explanations) > self._max_explanations:
            self._explanations.pop(0)
