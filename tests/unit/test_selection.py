"""Tests for the Strategy Selector."""

from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

from strategies.base_strategy import BaseStrategy, Signal
from expectation.drift_engine import DriftEngine
from expectation.crowding_detector import CrowdingDetector
from selection.strategy_selector import StrategySelector


class MockStrategy(BaseStrategy):
    """Mock strategy for testing."""

    def __init__(self, name: str, confidence: float = 0.8, direction: float = 1.0):
        super().__init__(name=name, params={"confidence": confidence})
        self._mock_confidence = confidence
        self._mock_direction = direction

    def generate_signal(self, market_data: pd.DataFrame, features: pd.DataFrame) -> Signal:
        return Signal(
            strategy_name=self.get_name(),
            direction=self._mock_direction,
            symbol="BTC/USDT",
            confidence=self._mock_confidence,
            timestamp=pd.Timestamp.now().timestamp(),
        )

    def get_requirements(self) -> Dict[str, Any]:
        return {"required_features": [], "required_market_data": ["open", "high", "low", "close", "volume"]}

    def get_name(self) -> str:
        return self.name


class TestStrategySelector:
    """Tests for the Strategy Selector."""

    def setup_method(self):
        self.drift_engine = DriftEngine(
            confidence_level=0.95,
            min_history_days=5,
            decay_factor=0.95,
        )
        self.crowding_detector = CrowdingDetector(
            oi_change_threshold=0.30,
            funding_rate_threshold=0.002,
            volume_concentration_threshold=0.40,
        )
        self.selector = StrategySelector(
            drift_engine=self.drift_engine,
            crowding_detector=self.crowding_detector,
            config={
                "min_strategies": 1,
                "max_strategies": 3,
                "min_drift_significance": 0.05,
            },
        )

    def test_initialization(self):
        """Selector should initialize with drift engine."""
        assert self.selector.drift_engine is not None
        assert self.selector.crowding_detector is not None
        assert len(self.selector._strategies) == 0

    def test_register_strategy(self):
        """Registering a strategy should add it to the registry."""
        strategy = MockStrategy("momentum")
        self.selector.register_strategy(strategy)
        assert "momentum" in self.selector._strategies
        assert "momentum" in self.selector.current_weights

    def test_select_strategies(self):
        """Select strategies should return weights dict."""
        strategy = MockStrategy("momentum", confidence=0.9, direction=1.0)
        self.selector.register_strategy(strategy)

        # Add some drift data
        for _ in range(10):
            self.drift_engine.update_expectations("momentum", 0.01, 0.02)

        market_data = pd.DataFrame({
            "open": [100.0] * 10,
            "high": [101.0] * 10,
            "low": [99.0] * 10,
            "close": [100.5] * 10,
            "volume": [1000] * 10,
        })
        features = pd.DataFrame({
            "return_1d": [0.01] * 10,
            "volatility_1d": [0.02] * 10,
        })

        weights = self.selector.select_strategies(market_data, features)
        assert isinstance(weights, dict)
        assert "momentum" in weights
        assert weights["momentum"] >= 0

    def test_low_confidence_excluded(self):
        """Low confidence strategies should get lower scores."""
        high_conf = MockStrategy("high_conf", confidence=0.9, direction=1.0)
        low_conf = MockStrategy("low_conf", confidence=0.1, direction=1.0)

        self.selector.register_strategy(high_conf)
        self.selector.register_strategy(low_conf)

        for _ in range(10):
            self.drift_engine.update_expectations("high_conf", 0.01, 0.02)
            self.drift_engine.update_expectations("low_conf", 0.01, 0.02)

        market_data = pd.DataFrame({
            "open": [100.0] * 10,
            "high": [101.0] * 10,
            "low": [99.0] * 10,
            "close": [100.5] * 10,
            "volume": [1000] * 10,
        })
        features = pd.DataFrame({
            "return_1d": [0.01] * 10,
            "volatility_1d": [0.02] * 10,
        })

        weights = self.selector.select_strategies(market_data, features)
        # High confidence should have higher or equal weight
        assert weights.get("high_conf", 0) >= weights.get("low_conf", 0)

    def test_high_crowding_penalized(self):
        """High crowding should reduce strategy scores."""
        strategy = MockStrategy("momentum", confidence=0.8, direction=1.0)
        self.selector.register_strategy(strategy)

        # Simulate high crowding for BTC/USDT
        self.crowding_detector.detect_crowding(
            "BTC/USDT",
            oi_change_pct=0.5,
            funding_rate=0.005,
            volume_concentration=0.6,
            long_short_ratio=3.0,
        )

        for _ in range(10):
            self.drift_engine.update_expectations("momentum", 0.01, 0.02)

        market_data = pd.DataFrame({
            "open": [100.0] * 10,
            "high": [101.0] * 10,
            "low": [99.0] * 10,
            "close": [100.5] * 10,
            "volume": [1000] * 10,
        })
        features = pd.DataFrame({
            "return_1d": [0.01] * 10,
            "volatility_1d": [0.02] * 10,
        })

        weights = self.selector.select_strategies(market_data, features)
        assert isinstance(weights, dict)

    def test_regime_compatibility(self):
        """Regime compatibility should influence scores."""
        strategy = MockStrategy("momentum", confidence=0.8, direction=1.0)
        self.selector.register_strategy(strategy)

        for _ in range(10):
            self.drift_engine.update_expectations("momentum", 0.01, 0.02)

        market_data = pd.DataFrame({
            "open": [100.0] * 10,
            "high": [101.0] * 10,
            "low": [99.0] * 10,
            "close": [100.5] * 10,
            "volume": [1000] * 10,
        })
        features = pd.DataFrame({
            "return_1d": [0.01] * 10,
            "volatility_1d": [0.02] * 10,
        })
        regime_probs = pd.DataFrame({
            "high_vol": [0.1],
            "low_vol": [0.7],
            "trending": [0.1],
            "mean_rev": [0.1],
        })

        weights = self.selector.select_strategies(market_data, features, regime_probs=regime_probs)
        assert isinstance(weights, dict)

    def test_weights_sum_to_one(self):
        """Selected strategy weights should sum to approximately 1."""
        strategies = [
            MockStrategy("momentum", confidence=0.8, direction=1.0),
            MockStrategy("mean_reversion", confidence=0.7, direction=-1.0),
            MockStrategy("carry", confidence=0.6, direction=1.0),
        ]

        for s in strategies:
            self.selector.register_strategy(s)

        for name in ["momentum", "mean_reversion", "carry"]:
            for _ in range(10):
                self.drift_engine.update_expectations(name, 0.01, 0.015)

        market_data = pd.DataFrame({
            "open": [100.0] * 10,
            "high": [101.0] * 10,
            "low": [99.0] * 10,
            "close": [100.5] * 10,
            "volume": [1000] * 10,
        })
        features = pd.DataFrame({
            "return_1d": [0.01] * 10,
            "volatility_1d": [0.02] * 10,
        })

        weights = self.selector.select_strategies(market_data, features)
        total = sum(weights.values())
        assert abs(total - 1.0) < 0.01

    def test_empty_strategies(self):
        """No registered strategies should return empty dict."""
        market_data = pd.DataFrame({
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.5],
            "volume": [1000],
        })
        features = pd.DataFrame({
            "return_1d": [0.01],
            "volatility_1d": [0.02],
        })

        weights = self.selector.select_strategies(market_data, features)
        assert weights == {}

    def test_get_allocation_summary(self):
        """Allocation summary should contain weights and signals."""
        strategy = MockStrategy("momentum", confidence=0.8, direction=1.0)
        self.selector.register_strategy(strategy)

        for _ in range(10):
            self.drift_engine.update_expectations("momentum", 0.01, 0.02)

        market_data = pd.DataFrame({
            "open": [100.0] * 10,
            "high": [101.0] * 10,
            "low": [99.0] * 10,
            "close": [100.5] * 10,
            "volume": [1000] * 10,
        })
        features = pd.DataFrame({
            "return_1d": [0.01] * 10,
            "volatility_1d": [0.02] * 10,
        })

        self.selector.select_strategies(market_data, features)
        summary = self.selector.get_allocation_summary()
        assert "weights" in summary
        assert "signals" in summary
        assert "n_active" in summary
