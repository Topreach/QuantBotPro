"""
Expectation Drift Model (EDM) Core Logic
=========================================
The central adaptive mechanism of the system.

The EDM answers: "Given today's environment, which decision-making process
deserves capital?" It does this by:

1. Computing expected returns for each strategy (via conditional models)
2. Measuring realized returns
3. Detecting statistically significant drift (expected vs realized)
4. Adjusting strategy weights based on drift direction and significance

This is NOT a prediction model. It is an ADAPTIVE ALLOCATION model.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from src.strategies.base_strategy import BaseStrategy, Signal

logger = logging.getLogger(__name__)


class DriftEngine:
    """
    Expectation Drift Model (EDM) core logic.
    
    The EDM is the brain of the adaptive allocation system:
    - It tracks what each strategy SHOULD have returned (expected)
    - It measures what each strategy ACTUALLY returned (realized)
    - It detects when the gap (drift) is statistically significant
    - It adjusts allocations to favor strategies with positive drift
    
    Key insight: Drift is not just "strategy X is working."
    Drift is "strategy X is outperforming its conditional expectation."
    This separates skill from luck and regime effects.
    """
    
    def __init__(
        self,
        confidence_level: float = 0.95,
        min_history_days: int = 30,
        decay_factor: float = 0.95,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.confidence_level = confidence_level
        self.z_threshold = stats.norm.ppf(confidence_level)  # ~1.96 for 95%
        self.min_history_days = min_history_days
        self.decay_factor = decay_factor
        self.config = config or {}
        
        # State per strategy
        self.expected_returns: Dict[str, List[float]] = {}
        self.realized_returns: Dict[str, List[float]] = {}
        self.drifts: Dict[str, List[float]] = {}
        self.z_scores: Dict[str, List[float]] = {}
        self.actions: Dict[str, List[str]] = {}
        
        # Current estimates
        self.current_expected: Dict[str, float] = {}
        self.current_std: Dict[str, float] = {}
        self.current_drift: Dict[str, float] = {}
        self.current_z_score: Dict[str, float] = {}
    
    def update_expectations(
        self,
        strategy: str,
        expected_return: float,
        realized_return: float,
    ):
        """
        Update drift tracking with new observation.
        
        Args:
            strategy: Strategy name
            expected_return: Model-predicted expected return
            realized_return: Actual realized return
        """
        # Initialize lists if needed
        if strategy not in self.expected_returns:
            self.expected_returns[strategy] = []
            self.realized_returns[strategy] = []
            self.drifts[strategy] = []
            self.z_scores[strategy] = []
            self.actions[strategy] = []
        
        # Store observations
        self.expected_returns[strategy].append(expected_return)
        self.realized_returns[strategy].append(realized_return)
        
        # Calculate drift
        drift = realized_return - expected_return
        self.drifts[strategy].append(drift)
        
        # Calculate running statistics
        drift_array = np.array(self.drifts[strategy])
        
        # Apply exponential decay weights
        n = len(drift_array)
        if n > 1:
            weights = np.array([self.decay_factor ** (n - 1 - i) for i in range(n)])
            weights = weights / np.sum(weights)
            
            weighted_mean = np.sum(drift_array * weights)
            weighted_var = np.sum(weights * (drift_array - weighted_mean) ** 2)
            weighted_std = np.sqrt(weighted_var) if weighted_var > 0 else 1e-10
        else:
            weighted_mean = drift_array[0]
            weighted_std = abs(drift_array[0]) + 1e-10
        
        # Apply minimum std floor to avoid extreme z-scores with few observations
        # Use 0.01 (1%) as minimum — anything below is noise, not signal
        MIN_STD_FLOOR = 0.01
        weighted_std = max(weighted_std, MIN_STD_FLOOR)
        
        # Z-score
        z_score = drift / weighted_std if weighted_std > 0 else 0.0
        
        # Determine action
        action = self._determine_action(z_score)
        
        # Store
        self.current_expected[strategy] = expected_return
        self.current_std[strategy] = weighted_std
        self.current_drift[strategy] = drift
        self.current_z_score[strategy] = z_score
        self.z_scores[strategy].append(z_score)
        self.actions[strategy].append(action)
        
        # Trim history
        max_history = 1000
        for lst in [self.expected_returns[strategy], self.realized_returns[strategy],
                    self.drifts[strategy], self.z_scores[strategy], self.actions[strategy]]:
            if len(lst) > max_history:
                lst[:len(lst) - max_history] = []
    
    def calculate_drift(self, strategy: str) -> Dict[str, Any]:
        """
        Calculate current drift statistics for a strategy.
        
        Returns:
            Dict with drift, significance, z_score, and recommended action
        """
        if strategy not in self.current_expected:
            return {
                'drift': 0.0,
                'significant': False,
                'z_score': 0.0,
                'expected': 0.0,
                'action': 'MAINTAIN',
            }
        
        drift = self.current_drift.get(strategy, 0.0)
        z_score = self.current_z_score.get(strategy, 0.0)
        expected = self.current_expected.get(strategy, 0.0)
        
        significant = abs(z_score) > self.z_threshold
        
        return {
            'drift': drift,
            'significant': significant,
            'z_score': z_score,
            'expected': expected,
            'action': self._determine_action(z_score),
            'n_observations': len(self.drifts.get(strategy, [])),
        }
    
    def get_all_drifts(self) -> Dict[str, Dict[str, Any]]:
        """Get drift statistics for all strategies."""
        return {
            strategy: self.calculate_drift(strategy)
            for strategy in self.expected_returns.keys()
        }
    
    def get_strategy_rankings(self) -> List[Tuple[str, float]]:
        """
        Rank strategies by drift Z-score.
        
        Returns:
            List of (strategy_name, z_score) sorted by performance
        """
        rankings = []
        for strategy in self.expected_returns.keys():
            z = self.current_z_score.get(strategy, 0.0)
            rankings.append((strategy, z))
        
        return sorted(rankings, key=lambda x: x[1], reverse=True)
    
    def _determine_action(self, z_score: float) -> str:
        """Determine action based on Z-score."""
        if abs(z_score) < self.z_threshold * 0.5:
            return 'MAINTAIN'
        elif z_score > self.z_threshold:
            return 'INCREASE'
        elif z_score > self.z_threshold * 0.5:
            return 'SLIGHT_INCREASE'
        elif z_score < -self.z_threshold:
            return 'REDUCE'
        elif z_score < -self.z_threshold * 0.5:
            return 'SLIGHT_REDUCE'
        else:
            return 'MAINTAIN'
    
    def get_drift_history(self, strategy: str) -> pd.DataFrame:
        """Get drift history for a strategy as DataFrame."""
        if strategy not in self.drifts:
            return pd.DataFrame()
        
        return pd.DataFrame({
            'expected': self.expected_returns[strategy],
            'realized': self.realized_returns[strategy],
            'drift': self.drifts[strategy],
            'z_score': self.z_scores[strategy],
            'action': self.actions[strategy],
        })
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of all drift states."""
        return {
            'n_strategies': len(self.expected_returns),
            'total_observations': sum(len(v) for v in self.drifts.values()),
            'strategies_with_significant_drift': sum(
                1 for s in self.expected_returns.keys()
                if abs(self.current_z_score.get(s, 0)) > self.z_threshold
            ),
            'rankings': self.get_strategy_rankings(),
        }
    
    def reset_strategy(self, strategy: str):
        """Reset drift tracking for a specific strategy."""
        for d in [self.expected_returns, self.realized_returns, self.drifts,
                  self.z_scores, self.actions]:
            d.pop(strategy, None)
        
        for d in [self.current_expected, self.current_std, self.current_drift,
                  self.current_z_score]:
            d.pop(strategy, None)
    
    def reset_all(self):
        """Reset all drift tracking."""
        self.expected_returns.clear()
        self.realized_returns.clear()
        self.drifts.clear()
        self.z_scores.clear()
        self.actions.clear()
        self.current_expected.clear()
        self.current_std.clear()
        self.current_drift.clear()
        self.current_z_score.clear()
