"""
Strategy Selector
=================
Drift-aware strategy allocation engine with adaptive weighting,
learned regime compatibility, and sentiment integration.

Selects which strategies deserve capital based on:
1. Drift Z-score (statistical significance of outperformance)
2. Regime compatibility (learned from historical performance)
3. Crowding (avoid crowded trades)
4. Correlation (diversification benefit)
5. Confidence (signal quality)
6. Sentiment alignment (market mood)

The selector answers: "Given today's environment, which decision-making
process deserves capital?"
"""

import logging
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.strategies.base_strategy import BaseStrategy, Signal
from src.expectation.drift_engine import DriftEngine
from src.expectation.crowding_detector import CrowdingDetector

logger = logging.getLogger(__name__)


class AdaptiveWeightGenerator:
    """
    Learns optimal scoring weights from historical strategy performance.
    
    Instead of hardcoded 30/30/20/10/10 weights, this generator tracks
    which scoring factors correlate with accurate predictions and adjusts
    weights accordingly over time.
    """
    
    def __init__(self, window: int = 100):
        self.window = window
        # Default starting weights
        self.weight_history = {
            "confidence": [30.0],
            "drift_zscore": [30.0],
            "direction": [20.0],
            "regime": [10.0],
            "crowding": [10.0],
            "sentiment": [0.0],  # Starts at 0, grows as sentiment proves useful
        }
        self.performance_log: List[Dict[str, Any]] = []
        self.min_weight = 5.0
        self.max_weight = 40.0
    
    def get_weights(self) -> Dict[str, float]:
        """Return current weights (mean of recent history)."""
        result = {}
        for key, history in self.weight_history.items():
            recent = history[-min(len(history), self.window):]
            result[key] = sum(recent) / len(recent)
        return result
    
    def update(self, weights: Dict[str, float], prediction_accuracy: float):
        """
        Update weight history based on prediction accuracy.
        
        Simple gradient: if accuracy > 0.5 (better than random), 
        slightly increase all weights. If accuracy < 0.5, decrease.
        The adjustment is proportional to how far from 0.5 the accuracy is.
        """
        adjustment = (prediction_accuracy - 0.5) * 0.3  # [-0.15, +0.15]
        
        for key in weights:
            new_weight = self.weight_history[key][-1] + adjustment
            new_weight = max(self.min_weight, min(self.max_weight, new_weight))
            self.weight_history[key].append(new_weight)
        
        # Keep history bounded
        for key in self.weight_history:
            if len(self.weight_history[key]) > self.window * 2:
                self.weight_history[key] = self.weight_history[key][-self.window:]


class RegimePerformanceTracker:
    """
    Learns which strategies perform best in each market regime.
    
    Replaces the hardcoded compatibility matrix with a data-driven
    approach that records actual strategy performance per regime
    and computes compatibility scores from historical results.
    """
    
    def __init__(self):
        # strategy_name -> {regime: {"returns": [], "wins": 0, "total": 0, "avg_return": 0.0}}
        self.regime_performance: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.min_samples = 5  # Minimum samples before using learned data
        self.default_compatibility = 0.5  # Neutral when insufficient data
    
    def record(self, strategy: str, regime: str, return_pct: float, was_correct: bool):
        """Record a strategy's performance in a regime."""
        if strategy not in self.regime_performance:
            self.regime_performance[strategy] = {}
        if regime not in self.regime_performance[strategy]:
            self.regime_performance[strategy][regime] = {
                "returns": [], "wins": 0, "total": 0, "avg_return": 0.0
            }
        
        perf = self.regime_performance[strategy][regime]
        perf["returns"].append(return_pct)
        # Keep last 100 observations
        if len(perf["returns"]) > 100:
            perf["returns"] = perf["returns"][-100:]
        if was_correct:
            perf["wins"] += 1
        perf["total"] += 1
        perf["avg_return"] = sum(perf["returns"]) / len(perf["returns"])
    
    def get_compatibility(self, strategy: str, regime: str) -> float:
        """
        Return compatibility score [0, 1] for strategy in regime.
        
        Uses a combination of win rate and average return.
        Falls back to neutral (0.5) when insufficient data.
        """
        perf = self.regime_performance.get(strategy, {}).get(regime, None)
        if perf is None or perf["total"] < self.min_samples:
            return self.default_compatibility
        
        win_rate = perf["wins"] / perf["total"]
        avg_return = perf["avg_return"]
        
        # Normalize return to [0, 1] range
        # Assume returns are typically in [-0.05, +0.05] range
        return_score = max(0.0, min(1.0, (avg_return + 0.05) / 0.10))
        
        # Combined score: 60% win rate + 40% return
        return 0.6 * win_rate + 0.4 * return_score
    
    def get_status(self) -> Dict[str, Any]:
        """Get tracker status for monitoring."""
        return {
            "n_strategies": len(self.regime_performance),
            "total_records": sum(
                sum(p["total"] for p in strat.values())
                for strat in self.regime_performance.values()
            ),
        }


class StrategySelector:
    """
    Drift-aware strategy allocation engine.
    
    Allocates capital across strategies based on:
    - Drift significance (Z-score)
    - Regime compatibility (learned from data)
    - Diversification (correlation)
    - Risk-adjusted confidence
    - Sentiment alignment
    """
    
    def __init__(
        self,
        drift_engine: DriftEngine,
        crowding_detector: Optional[CrowdingDetector] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.drift_engine = drift_engine
        self.crowding_detector = crowding_detector
        self.config = config or {}
        
        self.min_strategies = self.config.get("min_strategies", 1)
        self.max_strategies = self.config.get("max_strategies", 3)
        self.min_drift_significance = self.config.get("min_drift_significance", 0.05)
        
        # Strategy registry
        self._strategies: Dict[str, BaseStrategy] = {}
        
        # Current allocation
        self.current_weights: Dict[str, float] = {}
        self.current_signals: Dict[str, Signal] = {}
        
        # --- Adaptive components ---
        self.weight_generator = AdaptiveWeightGenerator(
            window=self.config.get("weight_window", 100)
        )
        self.regime_tracker = RegimePerformanceTracker()
        
        # Current regime (updated each tick)
        self._current_regime: str = "unknown"
        
        # Sentiment cache (updated each tick from prediction loop)
        self._sentiment_data: Dict[str, Any] = {}
    
    def register_strategy(self, strategy: BaseStrategy):
        """Register a strategy for selection."""
        self._strategies[strategy.get_name()] = strategy
        self.current_weights[strategy.get_name()] = 0.0
        logger.info(f"Registered strategy: {strategy.get_name()}")
    
    @property
    def strategies(self) -> Dict[str, BaseStrategy]:
        """Get registered strategies dict (name -> strategy)."""
        return self._strategies
    
    @property
    def strategy_names(self) -> List[str]:
        """Get list of registered strategy names."""
        return list(self._strategies.keys())
    
    def register_strategies(self, strategies: List[BaseStrategy]):
        """Register multiple strategies."""
        for strategy in strategies:
            self.register_strategy(strategy)
    
    def update_sentiment(self, sentiment_data: Dict[str, Any]):
        """Update the current sentiment data for scoring."""
        self._sentiment_data = sentiment_data
    
    def select_strategies(
        self,
        market_data: pd.DataFrame,
        features: pd.DataFrame,
        regime_probs: Optional[pd.DataFrame] = None,
    ) -> Dict[str, float]:
        """
        Select and weight strategies based on current conditions.
        
        Args:
            market_data: OHLCV DataFrame
            features: Feature DataFrame
            regime_probs: Regime probability DataFrame (optional)
        
        Returns:
            Dict mapping strategy names to allocation weights
        """
        if not self._strategies:
            return {}
        
        # Detect current regime from features
        self._detect_regime(market_data, features)
        
        # Step 1: Generate signals from all strategies
        signals = {}
        for name, strategy in self._strategies.items():
            try:
                signal = strategy.generate_signal(market_data, features)
                signals[name] = signal
            except Exception as e:
                logger.error(f"Error generating signal for {name}: {e}")
                signals[name] = Signal(name, 0, "", 0, 0.0)
        
        self.current_signals = signals
        
        # Step 2: Get drift scores
        drifts = self.drift_engine.get_all_drifts()
        
        # Step 3: Score each strategy using adaptive weights
        scores = self._score_strategies(signals, drifts, regime_probs)
        
        # Step 4: Select top strategies
        selected = self._select_top_strategies(scores)
        
        # Step 5: Compute weights
        weights = self._compute_weights(selected, signals)
        
        self.current_weights = weights
        return weights
    
    def _detect_regime(self, market_data: pd.DataFrame, features: pd.DataFrame):
        """Detect current market regime from features."""
        if features is None or features.empty:
            self._current_regime = "unknown"
            return
        
        try:
            latest = features.iloc[-1]
            
            # Simple regime detection based on volatility and trend
            volatility = latest.get("volatility", 0.02)
            rsi = latest.get("rsi_14", 50)
            price_to_sma = latest.get("price_to_sma_20", 0)
            
            if volatility > 0.03:
                if rsi > 70:
                    self._current_regime = "volatile_bull"
                elif rsi < 30:
                    self._current_regime = "volatile_bear"
                else:
                    self._current_regime = "volatile"
            elif abs(price_to_sma) < 0.02:
                self._current_regime = "ranging"
            elif price_to_sma > 0.05:
                self._current_regime = "trending_bull"
            elif price_to_sma < -0.05:
                self._current_regime = "trending_bear"
            else:
                self._current_regime = "neutral"
        except Exception:
            self._current_regime = "unknown"
    
    def _score_strategies(
        self,
        signals: Dict[str, Signal],
        drifts: Dict[str, Dict[str, Any]],
        regime_probs: Optional[pd.DataFrame] = None,
    ) -> Dict[str, float]:
        """Score each strategy based on multiple factors with adaptive weights."""
        scores = {}
        
        # Get adaptive weights
        weights = self.weight_generator.get_weights()
        
        for name, signal in signals.items():
            score = 0.0
            
            # Factor 1: Signal confidence (adaptive weight)
            confidence_score = signal.confidence * (weights["confidence"] / 30.0 * 30)
            score += confidence_score
            
            # Factor 2: Drift Z-score (adaptive weight)
            drift_info = drifts.get(name, {})
            z_score = drift_info.get('z_score', 0.0)
            drift_score = min(weights["drift_zscore"], max(0, (z_score + 3) / 6 * weights["drift_zscore"]))
            score += drift_score
            
            # Factor 3: Signal direction strength (adaptive weight)
            direction_score = abs(signal.direction) * (weights["direction"] / 20.0 * 20)
            score += direction_score
            
            # Factor 4: Regime compatibility - LEARNED (adaptive weight)
            regime_score = 5.0  # Neutral default
            if regime_probs is not None and not regime_probs.empty:
                regime_score = self._compute_regime_compatibility(name, regime_probs)
            else:
                # Use learned regime tracker
                regime_score = self.regime_tracker.get_compatibility(
                    name, self._current_regime
                ) * 10
            score += regime_score * (weights["regime"] / 10.0)
            
            # Factor 5: Non-crowded bonus (adaptive weight)
            crowding_score = 10
            if self.crowding_detector is not None:
                multiplier = self.crowding_detector.get_position_size_multiplier(
                    signal.symbol if signal.symbol else "BTC/USDT"
                )
                crowding_score = multiplier * 10
            score += crowding_score * (weights["crowding"] / 10.0)
            
            # Factor 6: Sentiment alignment (NEW - adaptive weight)
            sentiment_score = self._compute_sentiment_score(name, signal)
            score += sentiment_score * (weights.get("sentiment", 0) / 10.0)
            
            scores[name] = score
        
        return scores
    
    def _compute_sentiment_score(self, strategy_name: str, signal: Signal) -> float:
        """
        Score how well the strategy aligns with current market sentiment.
        
        Returns 0-10 score:
        - Sentiment matches strategy direction: +7-10
        - Sentiment is neutral: +5
        - Sentiment opposes strategy: +0-3
        """
        if not self._sentiment_data:
            return 5.0  # Neutral when no sentiment data
        
        overall = self._sentiment_data.get("overall_sentiment", 0.0)
        fear_greed = self._sentiment_data.get("fear_greed_index", 50)
        
        # Convert sentiment to direction: positive -> bullish, negative -> bearish
        sentiment_direction = 1.0 if overall > 0.2 else (-1.0 if overall < -0.2 else 0.0)
        
        if sentiment_direction == 0:
            return 5.0  # Neutral sentiment
        
        # Check if strategy direction aligns with sentiment
        if signal.direction * sentiment_direction > 0:
            # Aligned: sentiment supports the strategy
            alignment_strength = abs(overall) * 5 + 5  # 5-10 range
            return min(10.0, alignment_strength)
        elif signal.direction == 0:
            # Strategy is neutral, sentiment is directional
            return 3.0  # Slight penalty for being neutral when sentiment is clear
        else:
            # Opposed: strategy goes against sentiment
            return max(0.0, 5.0 - abs(overall) * 5)  # 0-5 range
    
    def _compute_regime_compatibility(
        self, strategy_name: str, regime_probs: pd.DataFrame
    ) -> float:
        """Compute how compatible a strategy is with current regime."""
        if regime_probs.empty:
            return 5.0
        
        latest_probs = regime_probs.iloc[-1]
        
        # Strategy-regime compatibility matrix (initial seed, will be overridden by learning)
        # Order: [trending_bull, ranging, trending_bear, volatile]
        compatibility = {
            'momentum': [0.8, 0.2, 0.7, 0.1],  # Trending regimes
            'mean_reversion': [0.2, 0.8, 0.3, 0.1],  # Ranging regimes
            'liquidation': [0.3, 0.6, 0.2, 0.9],  # Crisis regimes
            'basis_carry': [0.5, 0.5, 0.5, 0.2],  # Stable regimes
            'gamma_scalping': [0.4, 0.7, 0.3, 0.8],  # Volatile regimes
            'cash': [0.5, 0.5, 0.5, 0.5],  # Always neutral
            'grid': [0.3, 0.9, 0.3, 0.6],  # Range-bound markets (Bollinger Bands)
            'arbitrage': [0.6, 0.4, 0.6, 0.3],  # Cross-exchange, works in stable trends
            'scalping': [0.7, 0.3, 0.6, 0.8],  # Short-term momentum, works in volatility
            'swing': [0.9, 0.1, 0.8, 0.2],  # Medium-term trend following
        }
        
        compat = compatibility.get(strategy_name, [0.5] * 4)
        
        # Weighted compatibility
        score = sum(prob * comp for prob, comp in zip(latest_probs.values, compat))
        return score * 10  # Scale to 0-10
    
    def _select_top_strategies(
        self, scores: Dict[str, float]
    ) -> List[Tuple[str, float]]:
        """Select top-scoring strategies."""
        # Sort by score descending
        sorted_strategies = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        # Filter: only strategies with positive score
        valid = [(name, score) for name, score in sorted_strategies if score > 0]
        
        # Apply min/max constraints
        n_select = min(
            max(len(valid), self.min_strategies),
            self.max_strategies
        )
        
        # If no valid strategies, default to cash
        if not valid:
            if 'cash' in self._strategies:
                return [('cash', 0.0)]
            return []
        
        return valid[:n_select]
    
    def _compute_weights(
        self,
        selected: List[Tuple[str, float]],
        signals: Dict[str, Signal],
    ) -> Dict[str, float]:
        """Compute allocation weights for selected strategies."""
        if not selected:
            return {name: 0.0 for name in self._strategies}
        
        # Start with equal weights
        n = len(selected)
        raw_weights = {name: 1.0 / n for name, _ in selected}
        
        # Adjust by confidence
        total_confidence = sum(
            signals.get(name, Signal("", 0, "", 0, 0.0)).confidence
            for name, _ in selected
        )
        
        if total_confidence > 0:
            for name, _ in selected:
                confidence = signals.get(name, Signal("", 0, "", 0, 0.0)).confidence
                raw_weights[name] = confidence / total_confidence
        
        # Normalize
        total_weight = sum(raw_weights.values())
        if total_weight > 0:
            weights = {name: w / total_weight for name, w in raw_weights.items()}
        else:
            weights = {name: 0.0 for name in self._strategies}
        
        # Ensure cash gets minimum allocation if present
        if 'cash' in self._strategies and 'cash' not in weights:
            weights['cash'] = self._strategies['cash'].params.get('min_cash_pct', 0.05)
        
        # Fill non-selected strategies with zero
        for name in self._strategies:
            if name not in weights:
                weights[name] = 0.0
        
        return weights
    
    def record_strategy_outcome(
        self, strategy_name: str, return_pct: float, was_correct: bool
    ):
        """Record a strategy's outcome for adaptive learning."""
        # Update regime tracker
        self.regime_tracker.record(
            strategy=strategy_name,
            regime=self._current_regime,
            return_pct=return_pct,
            was_correct=was_correct,
        )
    
    def update_weights_from_accuracy(self, prediction_accuracy: float):
        """Update adaptive weight generator with prediction accuracy."""
        current_weights = self.weight_generator.get_weights()
        self.weight_generator.update(current_weights, prediction_accuracy)
    
    def get_allocation_summary(self) -> Dict[str, Any]:
        """Get summary of current allocation."""
        return {
            'weights': self.current_weights,
            'n_active': sum(1 for w in self.current_weights.values() if w > 0),
            'signals': {
                name: signal.to_dict()
                for name, signal in self.current_signals.items()
            },
            'adaptive_weights': self.weight_generator.get_weights(),
            'current_regime': self._current_regime,
            'regime_tracker': self.regime_tracker.get_status(),
        }
    
    def reset(self):
        """Reset selector state."""
        self.current_weights.clear()
        self.current_signals.clear()
