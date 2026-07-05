"""
Crowding Detector
=================
Detects crowded trades and positioning extremes using open interest,
funding rates, and volume concentration metrics.

Prevents the system from piling into trades that are already overcrowded,
which is a common source of alpha decay in quantitative strategies.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class CrowdingDetector:
    """
    Detects crowded trades and positioning extremes.
    
    Metrics:
    1. Open Interest (OI) change rate - rapid OI growth signals crowding
    2. Funding rate extremes - extreme funding = crowded positioning
    3. Volume concentration - high concentration = crowded
    4. Position sizing dispersion - everyone on same side = crowded
    
    When crowding is detected, the system should:
    - Reduce position sizes
    - Avoid entering crowded trades
    - Prepare for potential unwind/deleveraging
    """
    
    def __init__(
        self,
        oi_change_threshold: float = 0.30,
        funding_rate_threshold: float = 0.002,
        volume_concentration_threshold: float = 0.40,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.oi_change_threshold = oi_change_threshold
        self.funding_rate_threshold = funding_rate_threshold
        self.volume_concentration_threshold = volume_concentration_threshold
        self.config = config or {}
        
        # State
        self._crowding_history: Dict[str, List[float]] = {}
    
    def detect_crowding(
        self,
        symbol: str,
        oi_change_pct: Optional[float] = None,
        funding_rate: Optional[float] = None,
        volume_concentration: Optional[float] = None,
        long_short_ratio: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Detect crowding for a given symbol.
        
        Args:
            symbol: Trading pair
            oi_change_pct: Open interest change percentage
            funding_rate: Current funding rate
            volume_concentration: Volume concentration ratio
            long_short_ratio: Long/short position ratio
        
        Returns:
            Dict with crowding metrics and overall score
        """
        crowding_signals = {}
        crowding_score = 0.0
        
        # 1. Open Interest change
        if oi_change_pct is not None:
            oi_crowding = abs(oi_change_pct) > self.oi_change_threshold
            oi_score = min(1.0, abs(oi_change_pct) / (self.oi_change_threshold * 2))
            crowding_signals['oi_crowding'] = {
                'detected': bool(oi_crowding),
                'score': float(oi_score),
                'value': float(oi_change_pct),
            }
            crowding_score += oi_score * 0.3
        
        # 2. Funding rate extremes
        if funding_rate is not None:
            funding_crowding = abs(funding_rate) > self.funding_rate_threshold
            funding_score = min(1.0, abs(funding_rate) / (self.funding_rate_threshold * 2))
            crowding_signals['funding_crowding'] = {
                'detected': bool(funding_crowding),
                'score': float(funding_score),
                'value': float(funding_rate),
            }
            crowding_score += funding_score * 0.3
        
        # 3. Volume concentration
        if volume_concentration is not None:
            vol_crowding = volume_concentration > self.volume_concentration_threshold
            vol_score = min(1.0, volume_concentration / (self.volume_concentration_threshold * 2))
            crowding_signals['volume_crowding'] = {
                'detected': bool(vol_crowding),
                'score': float(vol_score),
                'value': float(volume_concentration),
            }
            crowding_score += vol_score * 0.2
        
        # 4. Long/short ratio extremes
        if long_short_ratio is not None:
            # Ratio > 2 or < 0.5 indicates crowding
            ls_crowding = long_short_ratio > 2.0 or long_short_ratio < 0.5
            ls_score = min(1.0, max(long_short_ratio, 1/long_short_ratio) / 3.0)
            crowding_signals['ls_ratio_crowding'] = {
                'detected': bool(ls_crowding),
                'score': float(ls_score),
                'value': float(long_short_ratio),
            }
            crowding_score += ls_score * 0.2
        
        # Overall assessment
        is_crowded = crowding_score > 0.5
        
        result = {
            'symbol': symbol,
            'is_crowded': is_crowded,
            'crowding_score': crowding_score,
            'signals': crowding_signals,
            'action': self._determine_action(crowding_score),
        }
        
        # Track history
        if symbol not in self._crowding_history:
            self._crowding_history[symbol] = []
        self._crowding_history[symbol].append(crowding_score)
        
        # Trim history
        if len(self._crowding_history[symbol]) > 100:
            self._crowding_history[symbol] = self._crowding_history[symbol][-100:]
        
        return result
    
    def _determine_action(self, crowding_score: float) -> str:
        """Determine action based on crowding score."""
        if crowding_score < 0.2:
            return 'NORMAL'
        elif crowding_score < 0.4:
            return 'CAUTION'
        elif crowding_score < 0.6:
            return 'REDUCE_SIZE'
        elif crowding_score < 0.8:
            return 'AVOID_ENTRY'
        else:
            return 'EXIT_POSITIONS'
    
    def get_crowding_trend(self, symbol: str, window: int = 10) -> float:
        """Get trend in crowding score (positive = increasing crowding)."""
        if symbol not in self._crowding_history:
            return 0.0
        
        history = self._crowding_history[symbol]
        if len(history) < window:
            return 0.0
        
        recent = history[-window:]
        return (recent[-1] - recent[0]) / window
    
    def get_most_crowded(self, top_n: int = 5) -> List[Tuple[str, float]]:
        """Get the most crowded symbols."""
        scores = []
        for symbol, history in self._crowding_history.items():
            if history:
                scores.append((symbol, history[-1]))
        
        return sorted(scores, key=lambda x: x[1], reverse=True)[:top_n]
    
    def get_position_size_multiplier(self, symbol: str) -> float:
        """
        Get position size multiplier based on crowding.
        
        Returns:
            Multiplier [0, 1] to apply to position size.
            1.0 = no crowding, 0.0 = maximum crowding (no position)
        """
        if symbol not in self._crowding_history or not self._crowding_history[symbol]:
            return 1.0
        
        score = self._crowding_history[symbol][-1]
        
        if score < 0.2:
            return 1.0
        elif score < 0.4:
            return 0.8
        elif score < 0.6:
            return 0.5
        elif score < 0.8:
            return 0.2
        else:
            return 0.0
    
    def reset(self):
        """Reset crowding detector state."""
        self._crowding_history.clear()
