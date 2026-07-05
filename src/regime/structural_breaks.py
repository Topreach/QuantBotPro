"""
Structural Break Detection
==========================
Detects structural breaks in market data using CUSUM and Bayesian
change point detection. Critical for preventing the system from
trading through regime changes with stale parameters.

Operational Reality Check:
- ✅ CUSUM for real-time change detection
- ✅ Bayesian change point for retrospective analysis
- ✅ Adaptive thresholds based on volatility regimes
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


class CUSUMDetector:
    """
    Cumulative Sum (CUSUM) change point detector.
    
    Detects changes in the mean of a sequence in real-time.
    Useful for detecting volatility shifts, trend changes, and
    structural breaks as they happen.
    """
    
    def __init__(
        self,
        drift: float = 0.005,
        threshold: float = 3.0,
        min_samples: int = 20,
    ):
        self.drift = drift
        self.threshold = threshold
        self.min_samples = min_samples
        
        self._cumsum_pos = 0.0
        self._cumsum_neg = 0.0
        self._mean = 0.0
        self._n_samples = 0
        self._change_points: List[int] = []
        self._history: List[float] = []
    
    def update(self, value: float) -> Dict[str, Any]:
        """
        Update detector with new observation.
        
        Args:
            value: New observation
        
        Returns:
            Dict with detection results
        """
        self._history.append(value)
        self._n_samples += 1
        
        if self._n_samples == 1:
            self._mean = value
            return {'change_detected': False, 'cusum_pos': 0.0, 'cusum_neg': 0.0}
        
        # Update running mean
        old_mean = self._mean
        self._mean = old_mean + (value - old_mean) / self._n_samples
        
        # Only start CUSUM accumulation after burn-in period to avoid
        # false positives during mean convergence
        if self._n_samples <= self.min_samples:
            # During burn-in, just update the mean without CUSUM
            return {
                'change_detected': False,
                'cusum_pos': 0.0,
                'cusum_neg': 0.0,
                'current_mean': self._mean,
                'n_samples': self._n_samples,
            }
        
        # Update CUSUM statistics
        deviation = value - self._mean - self.drift
        self._cumsum_pos = max(0, self._cumsum_pos + deviation)
        self._cumsum_neg = min(0, self._cumsum_neg + deviation)
        
        # Estimate standard deviation
        std = np.std(self._history) if len(self._history) > 1 else 1.0
        
        # Check for change
        change_detected = False
        if self._cumsum_pos > self.threshold * std:
            change_detected = True
            self._change_points.append(self._n_samples)
            self._reset()
        elif abs(self._cumsum_neg) > self.threshold * std:
            change_detected = True
            self._change_points.append(self._n_samples)
            self._reset()
        
        return {
            'change_detected': change_detected,
            'cusum_pos': self._cumsum_pos,
            'cusum_neg': self._cumsum_neg,
            'current_mean': self._mean,
            'n_samples': self._n_samples,
        }
    
    def _reset(self):
        """Reset CUSUM statistics after detecting a change."""
        self._cumsum_pos = 0.0
        self._cumsum_neg = 0.0
        self._n_samples = 0
        # Keep the history for reference but reset the mean
        self._mean = self._history[-1] if self._history else 0.0
    
    def get_change_points(self) -> List[int]:
        """Get indices of detected change points."""
        return self._change_points
    
    def has_changed_recently(self, window: int = 10) -> bool:
        """Check if a change was detected in the recent window."""
        if not self._change_points:
            return False
        return (self._n_samples - self._change_points[-1]) <= window


class BayesianChangePointDetector:
    """
    Bayesian change point detection using posterior probabilities.
    
    Uses a simple Bayesian model to estimate the probability of a
    change point at each observation. More robust than CUSUM for
    retrospective analysis but slower for real-time detection.
    """
    
    def __init__(self, prior_prob: float = 0.01, min_segment: int = 10):
        self.prior_prob = prior_prob
        self.min_segment = min_segment
    
    def detect(self, values: np.ndarray) -> pd.DataFrame:
        """
        Detect change points in a sequence using Bayesian approach.
        
        Args:
            values: Array of observations
        
        Returns:
            DataFrame with change point probabilities
        """
        n = len(values)
        if n < self.min_segment * 2:
            return pd.DataFrame({'cp_probability': np.zeros(n)})
        
        # Compute running statistics
        cumsum = np.cumsum(values)
        cumsum_sq = np.cumsum(values ** 2)
        
        cp_probs = np.zeros(n)
        
        for t in range(self.min_segment, n - self.min_segment):
            # Compute likelihood ratio for change point at position t
            n1 = t
            n2 = n - t
            
            mean1 = cumsum[t] / n1
            mean2 = (cumsum[-1] - cumsum[t]) / n2
            
            var1 = (cumsum_sq[t] / n1 - mean1 ** 2) + 1e-10
            var2 = ((cumsum_sq[-1] - cumsum_sq[t]) / n2 - mean2 ** 2) + 1e-10
            
            # Log-likelihood ratio
            llr = (
                -0.5 * n1 * np.log(2 * np.pi * var1)
                -0.5 * n2 * np.log(2 * np.pi * var2)
                +0.5 * n * np.log(2 * np.pi * (n1 * var1 + n2 * var2) / n)
            )
            
            # Posterior probability (simplified)
            cp_probs[t] = 1 / (1 + np.exp(-llr)) * self.prior_prob
        
        return pd.DataFrame({
            'cp_probability': cp_probs,
            'cp_detected': cp_probs > 0.5,
        })
    
    def get_segments(self, values: np.ndarray, threshold: float = 0.5) -> List[Tuple[int, int]]:
        """
        Get stable segments separated by change points.
        
        Returns:
            List of (start, end) tuples for each segment
        """
        result = self.detect(values)
        cp_indices = np.where(result['cp_detected'].values)[0]
        
        if len(cp_indices) == 0:
            return [(0, len(values))]
        
        segments = []
        start = 0
        for cp in cp_indices:
            if cp - start >= self.min_segment:
                segments.append((start, cp))
                start = cp
        
        if len(values) - start >= self.min_segment:
            segments.append((start, len(values)))
        
        return segments


class StructuralBreakDetector:
    """
    Combined structural break detector using CUSUM + Bayesian methods.
    
    Provides both real-time (CUSUM) and retrospective (Bayesian)
    change point detection for robust structural break awareness.
    """
    
    def __init__(
        self,
        cusum_drift: float = 0.005,
        cusum_threshold: float = 3.0,
        bayesian_prior: float = 0.01,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.config = config or {}
        self.cusum_drift = self.config.get("cusum_drift", cusum_drift)
        self.cusum_threshold = self.config.get("cusum_threshold", cusum_threshold)
        self.bayesian_prior = self.config.get("bayesian_cp_prior", bayesian_prior)
        
        # Detectors for different metrics
        self._cusum_price = CUSUMDetector(self.cusum_drift, self.cusum_threshold)
        self._cusum_volatility = CUSUMDetector(self.cusum_drift * 2, self.cusum_threshold * 1.5)
        self._cusum_volume = CUSUMDetector(self.cusum_drift * 3, self.cusum_threshold * 2)
        
        self._bayesian = BayesianChangePointDetector(self.bayesian_prior)
        
        # State
        self._break_history: List[Dict[str, Any]] = []
    
    def update(self, price: float, volatility: float, volume: float) -> Dict[str, Any]:
        """
        Update all detectors with new observations.
        
        Args:
            price: Current price
            volatility: Current volatility estimate
            volume: Current volume
        
        Returns:
            Dict with break detection results
        """
        price_result = self._cusum_price.update(price)
        vol_result = self._cusum_volatility.update(volatility)
        volume_result = self._cusum_volume.update(volume)
        
        # Combined break signal
        break_detected = (
            price_result['change_detected']
            or vol_result['change_detected']
            or volume_result['change_detected']
        )
        
        break_strength = 0.0
        if break_detected:
            break_strength = (
                (1.0 if price_result['change_detected'] else 0.0) * 0.5
                + (1.0 if vol_result['change_detected'] else 0.0) * 0.3
                + (1.0 if volume_result['change_detected'] else 0.0) * 0.2
            )
        
        result = {
            'break_detected': break_detected,
            'break_strength': break_strength,
            'price_change': price_result['change_detected'],
            'volatility_change': vol_result['change_detected'],
            'volume_change': volume_result['change_detected'],
            'cusum_price': price_result['cusum_pos'],
            'cusum_volatility': vol_result['cusum_pos'],
            'cusum_volume': volume_result['cusum_pos'],
        }
        
        self._break_history.append(result)
        
        return result
    
    def retrospective_analysis(self, prices: np.ndarray) -> pd.DataFrame:
        """
        Perform retrospective change point analysis.
        
        Args:
            prices: Historical price series
        
        Returns:
            DataFrame with change point probabilities
        """
        returns = np.diff(np.log(prices))
        return self._bayesian.detect(returns)
    
    def is_structural_break(self, lookback: int = 10) -> bool:
        """Check if a structural break occurred recently."""
        recent = self._break_history[-lookback:] if len(self._break_history) >= lookback else self._break_history
        return any(b['break_detected'] for b in recent)
    
    def get_break_frequency(self, window: int = 100) -> float:
        """Get frequency of structural breaks in recent window."""
        recent = self._break_history[-window:] if len(self._break_history) >= window else self._break_history
        if not recent:
            return 0.0
        return sum(1 for b in recent if b['break_detected']) / len(recent)
    
    def reset(self):
        """Reset all detectors."""
        self._cusum_price = CUSUMDetector(self.cusum_drift, self.cusum_threshold)
        self._cusum_volatility = CUSUMDetector(self.cusum_drift * 2, self.cusum_threshold * 1.5)
        self._cusum_volume = CUSUMDetector(self.cusum_drift * 3, self.cusum_threshold * 2)
        self._break_history.clear()
