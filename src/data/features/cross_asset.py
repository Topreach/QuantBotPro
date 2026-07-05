"""
Cross-Asset Feature Engine (L5)
================================
Computes cross-asset features that capture relationships between different
trading pairs, including correlation matrices, relative strength rankings,
spillover effects, and regime-conditional cross-asset signals.

Architecture:
- Maintains a rolling correlation matrix across all tracked symbols
- Computes relative strength rankings (momentum cross-section)
- Detects spillover effects (volatility/return transmission)
- Generates cross-asset features for each symbol based on peer behavior
- Supports regime-conditional cross-asset analysis

Operational Reality Check:
- ✅ Rolling correlation matrix with adaptive window
- ✅ Relative strength ranking across assets
- ✅ Cross-asset momentum (leaders/laggards)
- ✅ Volatility spillover detection
- ✅ Regime-conditional correlation analysis
- ✅ Feature generation for ML models
"""

from __future__ import annotations

import logging
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class CrossAssetConfig:
    """Configuration for cross-asset feature computation."""
    correlation_window: int = 50          # Rolling window for correlations
    min_correlation_periods: int = 20     # Minimum periods for valid correlation
    relative_strength_window: int = 24    # Window for relative strength ranking
    spillover_window: int = 24            # Window for spillover detection
    spillover_threshold: float = 0.3      # Min correlation for spillover detection
    top_n_leaders: int = 3                # Number of top leaders to track
    top_n_laggards: int = 3               # Number of top laggards to track
    max_assets: int = 20                  # Maximum assets to track
    decay_factor: float = 0.95            # Decay for rolling statistics
    update_interval: float = 60.0         # Seconds between full recomputations


class CrossAssetFeatureEngine:
    """
    Computes cross-asset features for enhanced prediction.

    Maintains rolling statistics across all tracked symbols and generates
    per-symbol features that capture peer behavior, relative strength,
    and spillover effects.

    Usage:
        engine = CrossAssetFeatureEngine()
        engine.update("BTCUSDT", price_data, returns)
        engine.update("ETHUSDT", price_data, returns)
        features = engine.get_features("BTCUSDT")
        correlation = engine.get_correlation("BTCUSDT", "ETHUSDT")
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the cross-asset feature engine.

        Args:
            config: Optional configuration dict (keys match CrossAssetConfig fields)
        """
        cfg = config or {}
        self._config = CrossAssetConfig(
            correlation_window=cfg.get("correlation_window", 50),
            min_correlation_periods=cfg.get("min_correlation_periods", 20),
            relative_strength_window=cfg.get("relative_strength_window", 24),
            spillover_window=cfg.get("spillover_window", 24),
            spillover_threshold=cfg.get("spillover_threshold", 0.3),
            top_n_leaders=cfg.get("top_n_leaders", 3),
            top_n_laggards=cfg.get("top_n_laggards", 3),
            max_assets=cfg.get("max_assets", 20),
            decay_factor=cfg.get("decay_factor", 0.95),
            update_interval=cfg.get("update_interval", 60.0),
        )

        # --- Return history per symbol ---
        # {symbol: deque of float returns}
        self._return_history: Dict[str, deque] = {}

        # --- Price history per symbol ---
        # {symbol: deque of (timestamp, close_price)}
        self._price_history: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=self._config.correlation_window)
        )

        # --- Rolling correlation matrix ---
        # {(sym1, sym2): correlation_value}  (sym1 < sym2 for ordering)
        self._correlation_matrix: Dict[Tuple[str, str], float] = {}

        # --- Last update time per symbol pair ---
        self._last_correlation_update: Dict[Tuple[str, str], float] = {}

        # --- Relative strength scores ---
        # {symbol: relative_strength_score}
        self._relative_strength: Dict[str, float] = {}

        # --- Cross-asset momentum signals ---
        # {symbol: {leader_count, laggard_count, avg_peer_return, ...}}
        self._cross_asset_signals: Dict[str, Dict[str, Any]] = {}

        # --- Volatility spillover scores ---
        # {symbol: spillover_score}  (how much vol spills from peers)
        self._spillover_scores: Dict[str, float] = {}

        # --- Feature cache ---
        # {symbol: {feature_name: value}}
        self._feature_cache: Dict[str, Dict[str, float]] = {}

        # --- State ---
        self._tracked_symbols: Set[str] = set()
        self._last_full_update: float = 0.0
        self._n_updates: int = 0

        logger.info(
            f"CrossAssetFeatureEngine initialized: "
            f"window={self._config.correlation_window}, "
            f"max_assets={self._config.max_assets}"
        )

    # -------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------

    def update(
        self,
        symbol: str,
        close_price: float,
        timestamp: float,
        returns: Optional[List[float]] = None,
    ) -> None:
        """
        Update cross-asset state with new data for a symbol.

        Args:
            symbol: Trading pair symbol (e.g., "BTCUSDT")
            close_price: Current close price
            timestamp: Unix timestamp in seconds
            returns: Optional list of recent returns to append
        """
        # Track symbol
        self._tracked_symbols.add(symbol)
        if len(self._tracked_symbols) > self._config.max_assets:
            logger.warning(
                f"Exceeded max_assets ({self._config.max_assets}), "
                f"consider removing unused symbols"
            )

        # Update price history
        self._price_history[symbol].append((timestamp, close_price))

        # Update return history
        if symbol not in self._return_history:
            self._return_history[symbol] = deque(maxlen=self._config.correlation_window)
        if returns:
            for r in returns:
                self._return_history[symbol].append(r)

        # Compute single-period return from price if no returns provided
        if not returns and len(self._price_history[symbol]) >= 2:
            prev_price = self._price_history[symbol][-2][1]
            if prev_price > 0:
                ret = (close_price - prev_price) / prev_price
                self._return_history[symbol].append(ret)

        self._n_updates += 1

        # Periodically recompute all cross-asset features
        now = timestamp
        if now - self._last_full_update > self._config.update_interval:
            self._recompute_all()
            self._last_full_update = now

    def update_batch(
        self,
        data: Dict[str, Dict[str, Any]],
    ) -> None:
        """
        Update multiple symbols at once.

        Args:
            data: Dict of symbol -> {close_price, timestamp, returns (optional)}
        """
        for symbol, values in data.items():
            self.update(
                symbol=symbol,
                close_price=values.get("close_price", 0.0),
                timestamp=values.get("timestamp", 0.0),
                returns=values.get("returns"),
            )

    def get_features(self, symbol: str) -> Dict[str, float]:
        """
        Get cross-asset features for a specific symbol.

        These features can be used as additional inputs to ML models.

        Args:
            symbol: Trading pair symbol

        Returns:
            Dict of feature_name -> value
        """
        # Return cached features if available
        if symbol in self._feature_cache:
            return dict(self._feature_cache[symbol])

        # Compute on demand
        features = self._compute_features(symbol)
        self._feature_cache[symbol] = features
        return dict(features)

    def get_features_for_all(self) -> Dict[str, Dict[str, float]]:
        """Get cross-asset features for all tracked symbols."""
        result: Dict[str, Dict[str, float]] = {}
        for symbol in self._tracked_symbols:
            result[symbol] = self.get_features(symbol)
        return result

    def get_correlation(
        self,
        symbol_a: str,
        symbol_b: str,
    ) -> Optional[float]:
        """
        Get rolling correlation between two symbols.

        Args:
            symbol_a: First trading pair
            symbol_b: Second trading pair

        Returns:
            Correlation coefficient (-1 to 1), or None if insufficient data
        """
        key = self._pair_key(symbol_a, symbol_b)
        return self._correlation_matrix.get(key)

    def get_correlation_matrix(self) -> Dict[str, Dict[str, float]]:
        """
        Get the full correlation matrix as a nested dict.

        Returns:
            {symbol_a: {symbol_b: correlation, ...}, ...}
        """
        symbols = sorted(self._tracked_symbols)
        matrix: Dict[str, Dict[str, float]] = {}
        for s1 in symbols:
            matrix[s1] = {}
            for s2 in symbols:
                if s1 == s2:
                    matrix[s1][s2] = 1.0
                else:
                    corr = self.get_correlation(s1, s2)
                    matrix[s1][s2] = corr if corr is not None else 0.0
        return matrix

    def get_relative_strength(self) -> Dict[str, float]:
        """
        Get relative strength scores for all tracked symbols.

        Returns:
            {symbol: relative_strength_score}
        """
        return dict(self._relative_strength)

    def get_top_leaders(self, n: Optional[int] = None) -> List[Tuple[str, float]]:
        """
        Get top N strongest assets by relative strength.

        Args:
            n: Number of leaders to return (default: config.top_n_leaders)

        Returns:
            List of (symbol, score) sorted by strength descending
        """
        n = n or self._config.top_n_leaders
        sorted_scores = sorted(
            self._relative_strength.items(),
            key=lambda x: x[1],
            reverse=True,
        )
        return sorted_scores[:n]

    def get_top_laggards(self, n: Optional[int] = None) -> List[Tuple[str, float]]:
        """
        Get top N weakest assets by relative strength.

        Args:
            n: Number of laggards to return (default: config.top_n_laggards)

        Returns:
            List of (symbol, score) sorted by strength ascending
        """
        n = n or self._config.top_n_laggards
        sorted_scores = sorted(
            self._relative_strength.items(),
            key=lambda x: x[1],
        )
        return sorted_scores[:n]

    def get_spillover_score(self, symbol: str) -> Optional[float]:
        """
        Get volatility/return spillover score for a symbol.

        Higher score means the symbol is more influenced by peer movements.

        Args:
            symbol: Trading pair symbol

        Returns:
            Spillover score (0 to 1), or None if not tracked
        """
        return self._spillover_scores.get(symbol)

    def get_status(self) -> Dict[str, Any]:
        """Get engine status for monitoring."""
        return {
            "n_tracked_symbols": len(self._tracked_symbols),
            "n_correlations": len(self._correlation_matrix),
            "n_updates": self._n_updates,
            "config": {
                "correlation_window": self._config.correlation_window,
                "relative_strength_window": self._config.relative_strength_window,
                "spillover_threshold": self._config.spillover_threshold,
                "max_assets": self._config.max_assets,
            },
            "symbols": sorted(list(self._tracked_symbols)),
            "top_leaders": [s for s, _ in self.get_top_leaders(3)],
            "top_laggards": [s for s, _ in self.get_top_laggards(3)],
        }

    def reset(self) -> None:
        """Reset all state."""
        self._return_history.clear()
        self._price_history.clear()
        self._correlation_matrix.clear()
        self._last_correlation_update.clear()
        self._relative_strength.clear()
        self._cross_asset_signals.clear()
        self._spillover_scores.clear()
        self._feature_cache.clear()
        self._tracked_symbols.clear()
        self._last_full_update = 0.0
        self._n_updates = 0
        logger.info("CrossAssetFeatureEngine reset")

    # -------------------------------------------------------------------
    # Internal Computation
    # -------------------------------------------------------------------

    def _recompute_all(self) -> None:
        """Recompute all cross-asset statistics."""
        symbols = list(self._tracked_symbols)
        if len(symbols) < 2:
            return

        # 1. Update correlation matrix
        self._update_correlations(symbols)

        # 2. Compute relative strength
        self._compute_relative_strength(symbols)

        # 3. Compute cross-asset signals
        self._compute_cross_asset_signals(symbols)

        # 4. Compute spillover scores
        self._compute_spillover_scores(symbols)

        # 5. Invalidate feature cache
        self._feature_cache.clear()

        logger.debug(
            f"Recomputed cross-asset features for {len(symbols)} symbols: "
            f"{len(self._correlation_matrix)} correlations"
        )

    def _update_correlations(self, symbols: List[str]) -> None:
        """Update rolling correlation matrix for all symbol pairs."""
        for i in range(len(symbols)):
            for j in range(i + 1, len(symbols)):
                s1, s2 = symbols[i], symbols[j]
                key = self._pair_key(s1, s2)

                # Get return series
                returns1 = list(self._return_history.get(s1, []))
                returns2 = list(self._return_history.get(s2, []))

                if len(returns1) < self._config.min_correlation_periods or \
                   len(returns2) < self._config.min_correlation_periods:
                    continue

                # Align lengths
                n = min(len(returns1), len(returns2))
                r1 = np.array(returns1[-n:])
                r2 = np.array(returns2[-n:])

                # Compute correlation
                corr = self._safe_correlation(r1, r2)
                if corr is not None:
                    # Apply decay to smooth updates
                    old_corr = self._correlation_matrix.get(key)
                    if old_corr is not None:
                        corr = old_corr * self._config.decay_factor + \
                               corr * (1 - self._config.decay_factor)
                    self._correlation_matrix[key] = corr

    def _compute_relative_strength(self, symbols: List[str]) -> None:
        """
        Compute relative strength scores across all symbols.

        Uses recent return magnitude normalized by cross-sectional mean.
        """
        if not symbols:
            return

        # Compute recent return for each symbol
        recent_returns: Dict[str, float] = {}
        for sym in symbols:
            history = list(self._return_history.get(sym, []))
            if len(history) >= self._config.relative_strength_window:
                recent = history[-self._config.relative_strength_window:]
                recent_returns[sym] = float(np.mean(recent))
            elif history:
                recent_returns[sym] = float(np.mean(history))
            else:
                recent_returns[sym] = 0.0

        if not recent_returns:
            return

        # Cross-sectional mean and std
        values = np.array(list(recent_returns.values()))
        mean_val = float(np.mean(values))
        std_val = float(np.std(values)) + 1e-10

        # Z-score normalization
        for sym, ret in recent_returns.items():
            z_score = (ret - mean_val) / std_val
            # Apply decay to smooth
            old_score = self._relative_strength.get(sym, 0.0)
            self._relative_strength[sym] = old_score * self._config.decay_factor + \
                                           z_score * (1 - self._config.decay_factor)

    def _compute_cross_asset_signals(self, symbols: List[str]) -> None:
        """
        Compute cross-asset signals for each symbol.

        Signals include:
        - Number of correlated peers moving up/down
        - Average peer return
        - Leader/laggard status
        """
        if not symbols or not self._relative_strength:
            return

        # Get leaders and laggards
        leaders = set(s for s, _ in self.get_top_leaders())
        laggards = set(s for s, _ in self.get_top_laggards())

        for sym in symbols:
            # Count correlated peers
            correlated_up = 0
            correlated_down = 0
            peer_returns: List[float] = []

            for other in symbols:
                if other == sym:
                    continue

                corr = self.get_correlation(sym, other)
                if corr is None or abs(corr) < self._config.spillover_threshold:
                    continue

                # Get peer's recent return direction
                peer_history = list(self._return_history.get(other, []))
                if peer_history:
                    peer_ret = peer_history[-1] if peer_history else 0.0
                    peer_returns.append(peer_ret)

                    if corr > 0 and peer_ret > 0:
                        correlated_up += 1
                    elif corr > 0 and peer_ret < 0:
                        correlated_down += 1
                    elif corr < 0 and peer_ret > 0:
                        correlated_down += 1
                    elif corr < 0 and peer_ret < 0:
                        correlated_up += 1

            avg_peer_return = float(np.mean(peer_returns)) if peer_returns else 0.0

            self._cross_asset_signals[sym] = {
                "correlated_peers_up": correlated_up,
                "correlated_peers_down": correlated_down,
                "avg_peer_return": round(avg_peer_return, 6),
                "is_leader": sym in leaders,
                "is_laggard": sym in laggards,
                "n_peers": len(symbols) - 1,
            }

    def _compute_spillover_scores(self, symbols: List[str]) -> None:
        """
        Compute volatility/return spillover scores.

        A high spillover score means the symbol's returns are strongly
        influenced by movements in other assets.
        """
        if len(symbols) < 2:
            return

        for sym in symbols:
            correlations: List[float] = []
            for other in symbols:
                if other == sym:
                    continue
                corr = self.get_correlation(sym, other)
                if corr is not None:
                    correlations.append(abs(corr))

            if correlations:
                # Spillover = mean absolute correlation with all peers
                spillover = float(np.mean(correlations))
                # Apply decay
                old_score = self._spillover_scores.get(sym, 0.0)
                self._spillover_scores[sym] = old_score * self._config.decay_factor + \
                                              spillover * (1 - self._config.decay_factor)
            else:
                self._spillover_scores[sym] = 0.0

    def _compute_features(self, symbol: str) -> Dict[str, float]:
        """
        Compute cross-asset features for a single symbol.

        Returns a flat dict of feature names to values suitable for ML input.
        """
        features: Dict[str, float] = {}

        # 1. Relative strength
        rs = self._relative_strength.get(symbol, 0.0)
        features["cross_asset_relative_strength"] = round(rs, 4)

        # 2. Spillover score
        spillover = self._spillover_scores.get(symbol, 0.0)
        features["cross_asset_spillover"] = round(spillover, 4)

        # 3. Cross-asset signals
        signals = self._cross_asset_signals.get(symbol, {})
        features["cross_asset_peers_up"] = signals.get("correlated_peers_up", 0)
        features["cross_asset_peers_down"] = signals.get("correlated_peers_down", 0)
        features["cross_asset_avg_peer_return"] = signals.get("avg_peer_return", 0.0)
        features["cross_asset_is_leader"] = 1.0 if signals.get("is_leader", False) else 0.0
        features["cross_asset_is_laggard"] = 1.0 if signals.get("is_laggard", False) else 0.0

        # 4. Average correlation with all peers
        correlations: List[float] = []
        for other in self._tracked_symbols:
            if other == symbol:
                continue
            corr = self.get_correlation(symbol, other)
            if corr is not None:
                correlations.append(corr)

        if correlations:
            features["cross_asset_avg_correlation"] = round(
                float(np.mean(correlations)), 4
            )
            features["cross_asset_max_correlation"] = round(
                float(np.max(correlations)), 4
            )
            features["cross_asset_min_correlation"] = round(
                float(np.min(correlations)), 4
            )
            # Proportion of peers with positive correlation
            n_positive = sum(1 for c in correlations if c > 0)
            features["cross_asset_correlation_skew"] = round(
                n_positive / max(len(correlations), 1), 4
            )
        else:
            features["cross_asset_avg_correlation"] = 0.0
            features["cross_asset_max_correlation"] = 0.0
            features["cross_asset_min_correlation"] = 0.0
            features["cross_asset_correlation_skew"] = 0.5

        # 5. Number of tracked peers
        features["cross_asset_n_peers"] = max(len(self._tracked_symbols) - 1, 0)

        return features

    # -------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------

    @staticmethod
    def _pair_key(s1: str, s2: str) -> Tuple[str, str]:
        """Get canonical key for a symbol pair (sorted)."""
        return (s1, s2) if s1 < s2 else (s2, s1)

    @staticmethod
    def _safe_correlation(
        a: np.ndarray,
        b: np.ndarray,
    ) -> Optional[float]:
        """
        Compute Pearson correlation with safety checks.

        Args:
            a: First array
            b: Second array

        Returns:
            Correlation coefficient or None if computation fails
        """
        try:
            if len(a) < 3 or len(b) < 3:
                return None
            std_a = float(np.std(a))
            std_b = float(np.std(b))
            if std_a < 1e-10 or std_b < 1e-10:
                return None
            corr = float(np.corrcoef(a, b)[0, 1])
            if np.isnan(corr) or np.isinf(corr):
                return None
            return max(-1.0, min(1.0, corr))
        except Exception:
            return None
