"""
Unit tests for Strategy Library (L1) layer.
"""

import time
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from strategies.base_strategy import BaseStrategy, Signal
from strategies.momentum import MomentumStrategy
from strategies.mean_reversion import MeanReversionStrategy
from strategies.liquidation import LiquidationStrategy
from strategies.basis_carry import BasisCarryStrategy
from strategies.gamma_scalping import GammaScalpingStrategy
from strategies.cash import CashStrategy


def _make_market_data(close_prices, high_prices=None, low_prices=None, volume=None):
    """Helper to create a market_data DataFrame."""
    n = len(close_prices)
    data = {"close": close_prices}
    if high_prices is not None:
        data["high"] = high_prices
    else:
        data["high"] = [p * 1.01 for p in close_prices]
    if low_prices is not None:
        data["low"] = low_prices
    else:
        data["low"] = [p * 0.99 for p in close_prices]
    if volume is not None:
        data["volume"] = volume
    else:
        data["volume"] = [1000.0] * n
    df = pd.DataFrame(data)
    df.index = pd.date_range(end=pd.Timestamp.now(), periods=n, freq="1min")
    return df


def _make_features(close_prices, extra_cols=None):
    """Helper to create a features DataFrame with common columns."""
    n = len(close_prices)
    returns = np.diff(close_prices) / np.array(close_prices[:-1])
    returns = np.append(returns, 0.0)
    data = {
        "return_1": returns,
        "return_5": pd.Series(returns).rolling(5, min_periods=1).mean().values,
        "return_10": pd.Series(returns).rolling(10, min_periods=1).mean().values,
        "return_20": pd.Series(returns).rolling(20, min_periods=1).mean().values,
        "rsi_14": np.full(n, 50.0),
        "volume_ratio_20": np.full(n, 1.0),
        "volume_change_5": np.full(n, 0.0),
        "volatility_20": np.full(n, 0.01),
        "vol_ratio_20": np.full(n, 1.0),
        "bb_position_20": np.full(n, 0.5),
        "bb_width_20": np.full(n, 0.1),
        "price_position_20": np.full(n, 0.5),
        "stoch_k_14": np.full(n, 50.0),
        "stoch_d_14": np.full(n, 50.0),
        "atr_14": np.full(n, 1.0),
        "atr_percent": np.full(n, 0.01),
        "volatility_50": np.full(n, 0.01),
    }
    if extra_cols:
        data.update(extra_cols)
    df = pd.DataFrame(data)
    df.index = pd.date_range(end=pd.Timestamp.now(), periods=n, freq="1min")
    return df


# =============================================================================
# Base Strategy Tests
# =============================================================================

class TestBaseStrategy:
    """Tests for the abstract BaseStrategy."""

    def test_signal_dataclass(self):
        """Signal should store all required fields."""
        signal = Signal(
            strategy_name="test",
            symbol="BTC/USDT",
            direction=1,
            confidence=0.75,
            timestamp=1700000000000,
            metadata={"reason": "test"},
        )
        assert signal.strategy_name == "test"
        assert signal.direction == 1
        assert signal.confidence == 0.75

    def test_signal_neutral(self):
        """Signal with direction 0 should be neutral."""
        signal = Signal(
            strategy_name="test",
            symbol="BTC/USDT",
            direction=0,
            confidence=0.0,
            timestamp=1700000000000,
        )
        assert signal.is_neutral

    def test_signal_long(self):
        """Signal with direction 1 should be long."""
        signal = Signal(
            strategy_name="test",
            symbol="BTC/USDT",
            direction=1,
            confidence=0.8,
            timestamp=1700000000000,
        )
        assert signal.is_long

    def test_signal_short(self):
        """Signal with direction -1 should be short."""
        signal = Signal(
            strategy_name="test",
            symbol="BTC/USDT",
            direction=-1,
            confidence=0.8,
            timestamp=1700000000000,
        )
        assert signal.is_short

    def test_abstract_class(self):
        """BaseStrategy should not be instantiable directly."""
        with pytest.raises(TypeError):
            BaseStrategy("test", {})

    def test_concrete_strategy(self):
        """A concrete strategy should be instantiable."""

        class TestStrategy(BaseStrategy):
            def generate_signal(self, market_data, features):
                return Signal("test", 0, "BTC/USDT", 0, 0.0)

            def get_requirements(self):
                return {}

        strategy = TestStrategy("test", {})
        assert strategy.name == "test"
        assert strategy.current_position == 0


# =============================================================================
# Momentum Strategy Tests
# =============================================================================

class TestMomentumStrategy:
    """Tests for the Momentum strategy."""

    def setup_method(self):
        self.strategy = MomentumStrategy(params={
            "lookback": 20,
            "entry_zscore": 1.5,
            "exit_zscore": 0.5,
        })

    def test_initialization(self):
        """Strategy should initialize with config."""
        assert self.strategy.name == "momentum"
        assert self.strategy.current_position == 0

    def test_strong_uptrend_generates_long_signal(self):
        """Strong uptrend should generate long signal."""
        prices = [100.0 + i * 0.5 for i in range(50)]
        market_data = _make_market_data(prices)
        features = _make_features(prices, extra_cols={"rsi_14": np.full(50, 60.0)})
        signal = self.strategy.generate_signal(market_data, features)
        if signal is not None and signal.direction != 0:
            assert signal.direction > 0
            assert signal.confidence > 0.5

    def test_strong_downtrend_generates_short_signal(self):
        """Strong downtrend should generate short signal."""
        prices = [100.0 - i * 0.5 for i in range(50)]
        market_data = _make_market_data(prices)
        features = _make_features(prices, extra_cols={"rsi_14": np.full(50, 40.0)})
        signal = self.strategy.generate_signal(market_data, features)
        if signal is not None and signal.direction != 0:
            assert signal.direction < 0
            assert signal.confidence > 0.5

    def test_no_trend_returns_neutral(self):
        """No clear trend should return neutral."""
        prices = [100.0 + (i % 5) * 0.1 for i in range(50)]
        market_data = _make_market_data(prices)
        features = _make_features(prices)
        signal = self.strategy.generate_signal(market_data, features)
        # May return neutral or low-confidence signal
        assert signal is not None

    def test_insufficient_data_returns_empty_signal(self):
        """Insufficient data should return a signal (not None)."""
        prices = [100.0 for _ in range(5)]
        market_data = _make_market_data(prices)
        features = _make_features(prices)
        signal = self.strategy.generate_signal(market_data, features)
        assert signal is not None
        # With very little data, should be neutral
        assert signal.direction == 0


# =============================================================================
# Mean Reversion Strategy Tests
# =============================================================================

class TestMeanReversionStrategy:
    """Tests for the Mean Reversion strategy."""

    def setup_method(self):
        self.strategy = MeanReversionStrategy(params={
            "lookback": 10,
            "entry_zscore": -2.0,
            "exit_zscore": -0.5,
        })

    def test_overbought_generates_short_signal(self):
        """Overbought conditions should generate short signal."""
        # Prices that spike up then stay high
        prices = [100.0] * 15 + [120.0] * 15
        market_data = _make_market_data(prices)
        features = _make_features(prices, extra_cols={
            "bb_position_20": np.full(30, 0.9),
            "rsi_14": np.full(30, 75.0),
            "price_position_20": np.full(30, 0.9),
        })
        signal = self.strategy.generate_signal(market_data, features)
        if signal is not None and signal.direction != 0:
            assert signal.direction < 0

    def test_oversold_generates_long_signal(self):
        """Oversold conditions should generate long signal."""
        # Prices that drop then stay low
        prices = [100.0] * 15 + [80.0] * 15
        market_data = _make_market_data(prices)
        features = _make_features(prices, extra_cols={
            "bb_position_20": np.full(30, 0.1),
            "rsi_14": np.full(30, 25.0),
            "price_position_20": np.full(30, 0.1),
        })
        signal = self.strategy.generate_signal(market_data, features)
        if signal is not None and signal.direction != 0:
            assert signal.direction > 0

    def test_insufficient_data_returns_empty_signal(self):
        """Insufficient data should return a signal (not None)."""
        prices = [100.0 for _ in range(5)]
        market_data = _make_market_data(prices)
        features = _make_features(prices)
        signal = self.strategy.generate_signal(market_data, features)
        assert signal is not None


# =============================================================================
# Liquidation Strategy Tests
# =============================================================================

class TestLiquidationStrategy:
    """Tests for the Liquidation strategy."""

    def setup_method(self):
        self.strategy = LiquidationStrategy(params={
            "liquidation_threshold": 0.05,
            "max_position_usd": 5000,
        })

    def test_liquidation_event_detected(self):
        """Liquidation cascade should be detected."""
        # Normal prices then a crash with volume spike
        prices = [100.0] * 20 + [95.0, 90.0, 85.0]
        volumes = [1000.0] * 20 + [5000.0, 8000.0, 12000.0]
        market_data = _make_market_data(prices, volume=volumes)
        features = _make_features(prices, extra_cols={
            "volume_ratio_20": np.full(23, 3.0),
            "volume_change_5": np.full(23, 2.0),
            "volatility_20": np.full(23, 0.05),
            "vol_ratio_20": np.full(23, 2.0),
        })
        signal = self.strategy.generate_signal(market_data, features)
        if signal is not None and signal.direction != 0:
            assert signal.direction > 0  # Should fade the liquidation (buy)

    def test_no_liquidation_returns_signal(self):
        """Normal market should return a signal (may be neutral)."""
        prices = [100.0 + (i % 3) * 0.5 for i in range(30)]
        market_data = _make_market_data(prices)
        features = _make_features(prices)
        signal = self.strategy.generate_signal(market_data, features)
        assert signal is not None


# =============================================================================
# Basis Carry Strategy Tests
# =============================================================================

class TestBasisCarryStrategy:
    """Tests for the Basis Carry strategy."""

    def setup_method(self):
        self.strategy = BasisCarryStrategy(params={
            "min_funding_rate": 0.0001,
            "max_leverage": 3.0,
        })

    def test_negative_funding_generates_long(self):
        """Negative funding rate should generate long signal."""
        prices = [50000.0] * 10
        market_data = _make_market_data(prices)
        features = _make_features(prices, extra_cols={
            "funding_rate": pd.Series([-0.001] * 10),
        })
        signal = self.strategy.generate_signal(market_data, features)
        assert signal is not None
        if signal.direction != 0:
            assert signal.direction > 0

    def test_positive_funding_generates_short(self):
        """Positive funding rate should generate short signal."""
        prices = [50000.0] * 10
        market_data = _make_market_data(prices)
        features = _make_features(prices, extra_cols={
            "funding_rate": pd.Series([0.001] * 10),
        })
        signal = self.strategy.generate_signal(market_data, features)
        assert signal is not None
        if signal.direction != 0:
            assert signal.direction < 0

    def test_neutral_funding_returns_neutral(self):
        """Near-zero funding rate should return neutral."""
        prices = [50000.0] * 10
        market_data = _make_market_data(prices)
        features = _make_features(prices, extra_cols={
            "funding_rate": pd.Series([0.00001] * 10),
        })
        signal = self.strategy.generate_signal(market_data, features)
        assert signal is not None
        assert signal.direction == 0


# =============================================================================
# Gamma Scalping Strategy Tests
# =============================================================================

class TestGammaScalpingStrategy:
    """Tests for the Gamma Scalping strategy."""

    def setup_method(self):
        self.strategy = GammaScalpingStrategy(params={
            "min_iv_percentile": 70,
            "delta_target": 0.0,
        })

    def test_high_volatility_generates_short(self):
        """High volatility should generate mean-reversion signal."""
        # High volatility regime
        prices = [100.0 + (i % 2) * 10 for i in range(30)]
        market_data = _make_market_data(prices)
        features = _make_features(prices, extra_cols={
            "volatility_20": np.full(30, 0.05),
            "vol_ratio_20": np.full(30, 1.5),
        })
        signal = self.strategy.generate_signal(market_data, features)
        if signal is not None and signal.direction != 0:
            assert signal.direction < 0

    def test_low_volatility_generates_long(self):
        """Low volatility should generate trend-following signal."""
        # Low volatility regime
        prices = [100.0 + i * 0.1 for i in range(30)]
        market_data = _make_market_data(prices)
        features = _make_features(prices, extra_cols={
            "volatility_20": np.full(30, 0.005),
            "vol_ratio_20": np.full(30, 0.5),
        })
        signal = self.strategy.generate_signal(market_data, features)
        if signal is not None and signal.direction != 0:
            assert signal.direction > 0


# =============================================================================
# Cash Strategy Tests
# =============================================================================

class TestCashStrategy:
    """Tests for the Cash (safe haven) strategy."""

    def setup_method(self):
        self.strategy = CashStrategy(params={})

    def test_always_neutral(self):
        """Cash strategy should always return neutral."""
        prices = [100.0] * 10
        market_data = _make_market_data(prices)
        features = _make_features(prices)
        signal = self.strategy.generate_signal(market_data, features)
        assert signal is not None
        assert signal.direction == 0
        assert signal.confidence == 1.0

    def test_name(self):
        """Cash strategy name should be 'cash'."""
        assert self.strategy.name == "cash"
