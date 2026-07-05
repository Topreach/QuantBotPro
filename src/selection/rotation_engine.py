"""
Strategy rotation engine for dynamically allocating capital across strategies.
Implements meta-learning for strategy selection based on regime, performance, and risk.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
from collections import deque, defaultdict


class RotationTrigger(Enum):
    """Triggers for strategy rotation."""
    REGIME_CHANGE = "regime_change"
    PERFORMANCE_DEGRADATION = "performance_degradation"
    RISK_BREACH = "risk_breach"
    CROWDING = "crowding"
    SCHEDULED = "scheduled"
    MANUAL = "manual"


@dataclass
class RotationDecision:
    """Decision to rotate strategy allocation."""
    trigger: RotationTrigger
    timestamp: str
    previous_allocations: Dict[str, float]
    new_allocations: Dict[str, float]
    rationale: str
    confidence: float
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StrategyScore:
    """Scored strategy for ranking."""
    name: str
    score: float
    regime_compatibility: float
    recent_performance: float
    risk_score: float
    crowding_score: float
    allocation: float = 0.0


class RotationEngine:
    """
    Dynamic strategy rotation engine that allocates capital based on:
    - Regime compatibility
    - Recent performance (with decay)
    - Risk metrics
    - Crowding detection
    - Correlation diversification
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._config = config or {}
        self._min_allocation = self._config.get("min_allocation", 0.05)
        self._max_allocation = self._config.get("max_allocation", 0.40)
        self._rotation_cooldown = self._config.get("rotation_cooldown_hours", 4)
        self._performance_window = self._config.get("performance_window", 50)
        self._decay_factor = self._config.get("decay_factor", 0.95)
        self._diversification_target = self._config.get("diversification_target", 0.3)

        # Strategy tracking
        self._strategy_scores: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=self._performance_window)
        )
        self._strategy_performance: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=self._performance_window)
        )
        self._strategy_allocations: Dict[str, float] = {}
        self._last_rotation_time: Optional[float] = None

        # Rotation history
        self._rotation_history: List[RotationDecision] = []
        self._max_history = self._config.get("max_history", 1000)

        # Correlation matrix
        self._return_correlations: Dict[Tuple[str, str], float] = {}

    def update_strategy_performance(
        self,
        strategy: str,
        return_value: float,
        score: float,
    ):
        """Update performance tracking for a strategy."""
        self._strategy_performance[strategy].append(return_value)
        self._strategy_scores[strategy].append(score)

    def compute_allocations(
        self,
        regime: str,
        strategy_scores: Dict[str, float],
        regime_compatibility: Dict[str, float],
        risk_scores: Dict[str, float],
        crowding_scores: Dict[str, float],
        force: bool = False,
    ) -> RotationDecision:
        """
        Compute optimal strategy allocations based on all inputs.
        Returns a RotationDecision if allocation changes are needed.
        """
        import time
        current_time = time.time()

        # Check cooldown
        if not force and self._last_rotation_time is not None:
            elapsed = (current_time - self._last_rotation_time) / 3600
            if elapsed < self._rotation_cooldown:
                # Return current allocations if within cooldown
                return RotationDecision(
                    trigger=RotationTrigger.SCHEDULED,
                    timestamp=pd.Timestamp.now().isoformat(),
                    previous_allocations=dict(self._strategy_allocations),
                    new_allocations=dict(self._strategy_allocations),
                    rationale="Within rotation cooldown period",
                    confidence=1.0,
                    details={"cooldown_remaining": self._rotation_cooldown - elapsed},
                )

        # Score all strategies
        scored = self._score_strategies(
            strategy_scores, regime_compatibility, risk_scores, crowding_scores
        )

        # Compute allocations
        allocations = self._compute_optimal_allocations(scored)

        # Check if allocation changed significantly
        prev = self._strategy_allocations
        significant_change = self._has_significant_change(prev, allocations)

        if not significant_change and not force:
            return RotationDecision(
                trigger=RotationTrigger.SCHEDULED,
                timestamp=pd.Timestamp.now().isoformat(),
                previous_allocations=dict(prev),
                new_allocations=dict(prev),
                rationale="No significant allocation change needed",
                confidence=1.0,
            )

        # Determine trigger
        trigger = self._determine_trigger(regime, risk_scores, crowding_scores)

        # Build rationale
        rationale = self._build_rationale(scored, allocations, trigger)

        decision = RotationDecision(
            trigger=trigger,
            timestamp=pd.Timestamp.now().isoformat(),
            previous_allocations=dict(prev),
            new_allocations=allocations,
            rationale=rationale,
            confidence=self._compute_confidence(scored),
            details={
                "regime": regime,
                "scored_strategies": [
                    {"name": s.name, "score": s.score, "allocation": s.allocation}
                    for s in scored
                ],
            },
        )

        # Apply rotation
        self._strategy_allocations = allocations
        self._last_rotation_time = current_time
        self._rotation_history.append(decision)

        if len(self._rotation_history) > self._max_history:
            self._rotation_history.pop(0)

        return decision

    def _score_strategies(
        self,
        strategy_scores: Dict[str, float],
        regime_compatibility: Dict[str, float],
        risk_scores: Dict[str, float],
        crowding_scores: Dict[str, float],
    ) -> List[StrategyScore]:
        """Score all strategies using weighted factors."""
        scored = []

        for name in strategy_scores:
            base_score = strategy_scores.get(name, 0.0)
            regime_score = regime_compatibility.get(name, 0.5)
            risk_score = 1.0 - risk_scores.get(name, 0.0)  # Invert: lower risk = higher score
            crowding_score = 1.0 - crowding_scores.get(name, 0.0)  # Invert

            # Recent performance with decay
            perf_history = list(self._strategy_performance.get(name, []))
            if perf_history:
                weights = [self._decay_factor ** i for i in range(len(perf_history))]
                weights = weights / np.sum(weights)
                recent_perf = float(np.average(perf_history, weights=weights))
            else:
                recent_perf = 0.0

            # Composite score
            score = (
                0.30 * base_score +
                0.25 * regime_score +
                0.20 * recent_perf +
                0.15 * risk_score +
                0.10 * crowding_score
            )

            scored.append(StrategyScore(
                name=name,
                score=score,
                regime_compatibility=regime_score,
                recent_performance=recent_perf,
                risk_score=risk_score,
                crowding_score=crowding_score,
            ))

        # Sort by score descending
        scored.sort(key=lambda s: s.score, reverse=True)
        return scored

    def _compute_optimal_allocations(
        self, scored: List[StrategyScore]
    ) -> Dict[str, float]:
        """Compute optimal capital allocations using risk parity approach."""
        if not scored:
            return {}

        n_strategies = len(scored)
        scores = np.array([s.score for s in scored])

        # Softmax normalization with temperature
        scores = scores - np.max(scores)
        exp_scores = np.exp(scores / 0.5)
        raw_weights = exp_scores / np.sum(exp_scores)

        # Apply min/max constraints
        allocations = {}
        remaining_weight = 1.0
        n_remaining = n_strategies

        for i, s in enumerate(scored):
            if n_remaining > 0:
                target = raw_weights[i] * remaining_weight * n_remaining / (n_remaining)
            else:
                target = 0.0

            allocation = np.clip(target, self._min_allocation, self._max_allocation)
            allocations[s.name] = float(allocation)
            remaining_weight -= allocation
            n_remaining -= 1

        # Normalize to sum to 1.0
        total = sum(allocations.values())
        if total > 0:
            allocations = {k: v / total for k, v in allocations.items()}

        # Apply allocation to scored objects
        for s in scored:
            s.allocation = allocations.get(s.name, 0.0)

        return allocations

    def _has_significant_change(
        self, prev: Dict[str, float], new: Dict[str, float], threshold: float = 0.05
    ) -> bool:
        """Check if allocation changes exceed threshold."""
        all_keys = set(prev.keys()) | set(new.keys())
        for key in all_keys:
            diff = abs(new.get(key, 0.0) - prev.get(key, 0.0))
            if diff > threshold:
                return True
        return False

    def _determine_trigger(
        self,
        regime: str,
        risk_scores: Dict[str, float],
        crowding_scores: Dict[str, float],
    ) -> RotationTrigger:
        """Determine what triggered the rotation."""
        # Check for risk breaches
        if any(v > 0.8 for v in risk_scores.values()):
            return RotationTrigger.RISK_BREACH

        # Check for crowding
        if any(v > 0.7 for v in crowding_scores.values()):
            return RotationTrigger.CROWDING

        # Check for regime change indicators
        if regime in ("breakdown", "high_volatility"):
            return RotationTrigger.REGIME_CHANGE

        return RotationTrigger.SCHEDULED

    def _build_rationale(
        self,
        scored: List[StrategyScore],
        allocations: Dict[str, float],
        trigger: RotationTrigger,
    ) -> str:
        """Build human-readable rationale for the rotation."""
        parts = [f"Rotation triggered by {trigger.value}"]

        if scored:
            top = scored[0]
            parts.append(f"Top strategy: {top.name} (score: {top.score:.3f})")

        top_alloc = max(allocations.items(), key=lambda x: x[1])
        parts.append(f"Highest allocation: {top_alloc[0]} ({top_alloc[1]:.1%})")

        return " | ".join(parts)

    def _compute_confidence(self, scored: List[StrategyScore]) -> float:
        """Compute confidence in the rotation decision."""
        if len(scored) < 2:
            return 0.5

        scores = [s.score for s in scored]
        score_range = max(scores) - min(scores)
        score_std = np.std(scores)

        # Higher confidence when there's clear separation
        confidence = min(1.0, score_range / 0.5) * min(1.0, score_std / 0.2)
        return float(confidence)

    def get_current_allocations(self) -> Dict[str, float]:
        """Get current strategy allocations."""
        return dict(self._strategy_allocations)

    def get_rotation_history(
        self, limit: int = 10
    ) -> List[Dict[str, Any]]:
        """Get recent rotation decisions."""
        recent = self._rotation_history[-limit:]
        return [
            {
                "trigger": d.trigger.value,
                "timestamp": d.timestamp,
                "rationale": d.rationale,
                "confidence": d.confidence,
                "n_strategies": len(d.new_allocations),
            }
            for d in recent
        ]

    def get_rotation_frequency(self, window: int = 100) -> float:
        """Get rotation frequency over recent window."""
        recent = self._rotation_history[-window:]
        if len(recent) < 2:
            return 0.0

        timestamps = [pd.Timestamp(r.timestamp) for r in recent]
        time_span = (timestamps[-1] - timestamps[0]).total_seconds() / 3600
        if time_span <= 0:
            return 0.0

        return len(recent) / time_span

    def get_status(self) -> Dict[str, Any]:
        """Get rotation engine status."""
        return {
            "n_strategies": len(self._strategy_allocations),
            "current_allocations": self._strategy_allocations,
            "total_rotations": len(self._rotation_history),
            "rotation_frequency": self.get_rotation_frequency(),
            "last_rotation": self._rotation_history[-1].timestamp
            if self._rotation_history else None,
            "cooldown_hours": self._rotation_cooldown,
        }

    def reset(self):
        """Reset the rotation engine state."""
        self._strategy_scores.clear()
        self._strategy_performance.clear()
        self._strategy_allocations.clear()
        self._rotation_history.clear()
        self._return_correlations.clear()
        self._last_rotation_time = None
