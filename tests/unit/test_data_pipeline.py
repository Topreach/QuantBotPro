"""
Unit tests for the Data Pipeline (L0) layer.
"""

import time
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from data.ingestion.base_connector import (
    BaseConnector,
    DataCallback,
    OHLCV,
    OrderBook,
    OrderBookLevel,
    Tick,
)
from data.quality.data_gate import DataQualityGate, QualityReport
from data.features.feature_engine import FeatureEngine


# =============================================================================
# Base Connector Tests
# =============================================================================

class TestDataModels:
    """Tests for data model dataclasses."""

    def test_tick_creation(self):
        """Tick should be created with required fields."""
        tick = Tick(
            symbol="BTC/USDT",
            exchange="binance",
            timestamp=1700000000000,
            bid=49950.0,
            ask=50050.0,
            last_price=50000.0,
            volume=1.5,
            bid_size=10.0,
            ask_size=10.0,
        )
        assert tick.symbol == "BTC/USDT"
        assert tick.last_price == 50000.0
        assert tick.mid_price == 50000.0

    def test_tick_to_dict(self):
        """Tick.to_dict() should return serializable dict."""
        tick = Tick(
            symbol="BTC/USDT",
            exchange="binance",
            timestamp=1700000000000,
            bid=49950.0,
            ask=50050.0,
            last_price=50000.0,
            volume=1.5,
            bid_size=10.0,
            ask_size=10.0,
        )
        d = tick.to_dict()
        assert d["symbol"] == "BTC/USDT"
        assert d["last_price"] == 50000.0

    def test_order_book_level(self):
        """OrderBookLevel should store price and size."""
        level = OrderBookLevel(price=50000.0, size=10.0)
        assert level.price == 50000.0
        assert level.size == 10.0

    def test_order_book_spread(self):
        """OrderBook.spread should compute bid-ask spread."""
        book = OrderBook(
            symbol="BTC/USDT",
            exchange="binance",
            timestamp=1700000000000,
            bids=[OrderBookLevel(50000.0, 10.0)],
            asks=[OrderBookLevel(50100.0, 10.0)],
        )
        assert book.spread == 100.0

    def test_order_book_mid_price(self):
        """OrderBook.mid_price should compute midpoint."""
        book = OrderBook(
            symbol="BTC/USDT",
            exchange="binance",
            timestamp=1700000000000,
            bids=[OrderBookLevel(50000.0, 10.0)],
            asks=[OrderBookLevel(50100.0, 10.0)],
        )
        assert book.mid_price == 50050.0

    def test_ohlcv_creation(self):
        """OHLCV should be created with required fields."""
        candle = OHLCV(
            symbol="BTC/USDT",
            exchange="binance",
            timestamp=1700000000000,
            open=50000.0,
            high=51000.0,
            low=49000.0,
            close=50500.0,
            volume=1000.0,
        )
        assert candle.open == 50000.0
        assert candle.close == 50500.0

    def test_ohlcv_to_dict(self):
        """OHLCV.to_dict() should return serializable dict."""
        candle = OHLCV(
            symbol="BTC/USDT",
            exchange="binance",
            timestamp=1700000000000,
            open=50000.0,
            high=51000.0,
            low=49000.0,
            close=50500.0,
            volume=1000.0,
        )
        d = candle.to_dict()
        assert d["open"] == 50000.0
        assert d["close"] == 50500.0

    def test_data_callback(self):
        """DataCallback should be callable."""
        callback = DataCallback()
        callback.on_tick = lambda t: None
        callback.on_ohlcv = lambda o: None
        callback.on_orderbook = lambda o: None
        assert callable(callback.on_tick)
        assert callable(callback.on_ohlcv)
        assert callable(callback.on_orderbook)


class TestBaseConnector:
    """Tests for the abstract BaseConnector."""

    def test_cannot_instantiate_abstract(self):
        """BaseConnector should not be instantiable directly."""
        with pytest.raises(TypeError):
            BaseConnector("test", "api_key", "api_secret")

    def test_concrete_implementation(self):
        """A concrete implementation should be instantiable."""

        class ConcreteConnector(BaseConnector):
            async def connect(self): pass
            async def disconnect(self): pass
            async def subscribe_ticker(self, symbol): pass
            async def subscribe_orderbook(self, symbol, depth=10): pass
            async def subscribe_ohlcv(self, symbol, timeframe="1m"): pass
            async def fetch_ohlcv(self, symbol, timeframe="1m", since=None, limit=500): pass
            async def fetch_orderbook(self, symbol, depth=10): pass
            async def fetch_ticker(self, symbol): pass
            async def get_balance(self): pass
            async def get_positions(self): pass
            async def place_order(self, symbol, order_type, side, quantity, price=None, params=None): pass
            async def cancel_order(self, order_id, symbol): pass
            async def get_order_status(self, order_id, symbol): pass

        connector = ConcreteConnector("binance", "key", "secret")
        assert connector.exchange_name == "binance"
        assert connector.api_key == "key"
        assert connector.api_secret == "secret"


# =============================================================================
# Data Quality Gate Tests
# =============================================================================

class TestDataQualityGate:
    """Tests for the Data Quality Gate."""

    def setup_method(self):
        self.gate = DataQualityGate(config={
            "max_price_change_pct": 10.0,
            "max_spread_pct": 5.0,
            "min_volume_usd": 1000.0,
            "max_gap_seconds": 60.0,
            "outlier_zscore_threshold": 5.0,
        })

    def test_valid_tick_passes(self):
        """A valid tick should pass all checks."""
        tick = Tick(
            symbol="BTC/USDT",
            exchange="binance",
            timestamp=int(time.time() * 1000),
            bid=49950.0,
            ask=50050.0,
            last_price=50000.0,
            volume=1.5,
            bid_size=10.0,
            ask_size=10.0,
        )
        report = self.gate.validate_tick(tick)
        assert report.passed
        assert len(report.failures) == 0

    def test_negative_price_fails(self):
        """Negative price should fail validation."""
        tick = Tick(
            symbol="BTC/USDT",
            exchange="binance",
            timestamp=int(time.time() * 1000),
            bid=49950.0,
            ask=50050.0,
            last_price=-100.0,
            volume=1.5,
            bid_size=10.0,
            ask_size=10.0,
        )
        report = self.gate.validate_tick(tick)
        assert not report.passed
        assert any("price" in f.lower() for f in report.failures)

    def test_zero_volume_warns(self):
        """Zero volume should generate a warning, not a failure."""
        tick = Tick(
            symbol="BTC/USDT",
            exchange="binance",
            timestamp=int(time.time() * 1000),
            bid=49950.0,
            ask=50050.0,
            last_price=50000.0,
            volume=0.0,
            bid_size=10.0,
            ask_size=10.0,
        )
        report = self.gate.validate_tick(tick)
        assert report.passed  # Volume is a warning, not a failure
        assert len(report.warnings) > 0
        assert any("volume" in w.lower() for w in report.warnings)

    def test_stale_timestamp_fails(self):
        """Old timestamp should fail validation."""
        tick = Tick(
            symbol="BTC/USDT",
            exchange="binance",
            timestamp=1000000,  # Very old
            bid=49950.0,
            ask=50050.0,
            last_price=50000.0,
            volume=1.5,
            bid_size=10.0,
            ask_size=10.0,
        )
        report = self.gate.validate_tick(tick)
        assert not report.passed

    def test_price_jump_detected(self):
        """Large price jump should be detected."""
        # First tick establishes baseline
        tick1 = Tick(
            symbol="BTC/USDT",
            exchange="binance",
            timestamp=int(time.time() * 1000),
            bid=49950.0,
            ask=50050.0,
            last_price=50000.0,
            volume=1.0,
            bid_size=10.0,
            ask_size=10.0,
        )
        self.gate.validate_tick(tick1)

        # Second tick with huge jump
        tick2 = Tick(
            symbol="BTC/USDT",
            exchange="binance",
            timestamp=int(time.time() * 1000),
            bid=59950.0,
            ask=60050.0,
            last_price=60000.0,
            volume=1.0,
            bid_size=10.0,
            ask_size=10.0,
        )
        report = self.gate.validate_tick(tick2)
        # 60000/50000 = 20% change, threshold is 10%
        assert not report.passed

    def test_valid_ohlcv_passes(self):
        """Valid OHLCV should pass all checks."""
        candle = OHLCV(
            symbol="BTC/USDT",
            exchange="binance",
            timestamp=int(time.time() * 1000),
            open=50000.0,
            high=51000.0,
            low=49000.0,
            close=50500.0,
            volume=1000.0,
        )
        report = self.gate.validate_ohlcv(candle)
        assert report.passed

    def test_invalid_ohlcv_high_low(self):
        """OHLCV with high < low should fail."""
        candle = OHLCV(
            symbol="BTC/USDT",
            exchange="binance",
            timestamp=int(time.time() * 1000),
            open=50000.0,
            high=49000.0,  # High < Low
            low=51000.0,
            close=50500.0,
            volume=1000.0,
        )
        report = self.gate.validate_ohlcv(candle)
        assert not report.passed

    def test_data_gate_statistics(self):
        """DataGate should track validation statistics."""
        tick = Tick(
            symbol="BTC/USDT",
            exchange="binance",
            timestamp=int(time.time() * 1000),
            bid=49950.0,
            ask=50050.0,
            last_price=50000.0,
            volume=1.0,
            bid_size=10.0,
            ask_size=10.0,
        )
        self.gate.validate_tick(tick)
        stats = self.gate.get_stats()
        assert stats["total_ticks_received"] > 0
        assert stats["total_ticks_passed"] > 0

    def test_reset_statistics(self):
        """Reset should clear statistics."""
        tick = Tick(
            symbol="BTC/USDT",
            exchange="binance",
            timestamp=int(time.time() * 1000),
            bid=49950.0,
            ask=50050.0,
            last_price=50000.0,
            volume=1.0,
            bid_size=10.0,
            ask_size=10.0,
        )
        self.gate.validate_tick(tick)
        self.gate.reset()
        stats = self.gate.get_stats()
        assert stats["total_ticks_received"] == 0


# =============================================================================
# Feature Engine Tests
# =============================================================================

class TestFeatureEngine:
    """Tests for the Feature Engine."""

    def setup_method(self):
        self.engine = FeatureEngine(config={
            "lookback_windows": [5, 10, 20],
            "include_technical": True,
            "include_microstructure": False,
        })

    def test_compute_features_returns_dataframe(self):
        """compute_features should return a DataFrame with feature columns."""
        n = 100
        df = pd.DataFrame({
            "open": [100.0 + i * 0.1 for i in range(n)],
            "high": [105.0 + i * 0.1 for i in range(n)],
            "low": [95.0 + i * 0.1 for i in range(n)],
            "close": [100.0 + i * 0.1 for i in range(n)],
            "volume": [1000.0 + i * 10 for i in range(n)],
        })
        features = self.engine.compute_features(df)
        assert isinstance(features, pd.DataFrame)
        assert len(features) > 0

    def test_compute_features_includes_rsi(self):
        """Feature output should include RSI columns."""
        n = 100
        df = pd.DataFrame({
            "open": [100.0 + i * 0.1 for i in range(n)],
            "high": [105.0 + i * 0.1 for i in range(n)],
            "low": [95.0 + i * 0.1 for i in range(n)],
            "close": [100.0 + i * 0.1 for i in range(n)],
            "volume": [1000.0 + i * 10 for i in range(n)],
        })
        features = self.engine.compute_features(df)
        assert "rsi_14" in features.columns

    def test_compute_features_includes_macd(self):
        """Feature output should include MACD columns."""
        n = 100
        df = pd.DataFrame({
            "open": [100.0 + i * 0.1 for i in range(n)],
            "high": [105.0 + i * 0.1 for i in range(n)],
            "low": [95.0 + i * 0.1 for i in range(n)],
            "close": [100.0 + i * 0.1 for i in range(n)],
            "volume": [1000.0 + i * 10 for i in range(n)],
        })
        features = self.engine.compute_features(df)
        assert "macd" in features.columns
        assert "macd_signal" in features.columns
        assert "macd_histogram" in features.columns

    def test_compute_features_includes_bollinger_bands(self):
        """Feature output should include Bollinger Bands columns."""
        n = 100
        df = pd.DataFrame({
            "open": [100.0 + i * 0.1 for i in range(n)],
            "high": [105.0 + i * 0.1 for i in range(n)],
            "low": [95.0 + i * 0.1 for i in range(n)],
            "close": [100.0 + i * 0.1 for i in range(n)],
            "volume": [1000.0 + i * 10 for i in range(n)],
        })
        features = self.engine.compute_features(df)
        assert "bb_upper_20" in features.columns
        assert "bb_lower_20" in features.columns

    def test_compute_features_includes_atr(self):
        """Feature output should include ATR columns."""
        n = 100
        df = pd.DataFrame({
            "open": [100.0 + i * 0.1 for i in range(n)],
            "high": [105.0 + i * 0.1 for i in range(n)],
            "low": [95.0 + i * 0.1 for i in range(n)],
            "close": [100.0 + i * 0.1 for i in range(n)],
            "volume": [1000.0 + i * 10 for i in range(n)],
        })
        features = self.engine.compute_features(df)
        assert "atr_14" in features.columns

    def test_compute_features_includes_stochastic(self):
        """Feature output should include stochastic columns."""
        n = 100
        df = pd.DataFrame({
            "open": [100.0 + i * 0.1 for i in range(n)],
            "high": [105.0 + i * 0.1 for i in range(n)],
            "low": [95.0 + i * 0.1 for i in range(n)],
            "close": [100.0 + i * 0.1 for i in range(n)],
            "volume": [1000.0 + i * 10 for i in range(n)],
        })
        features = self.engine.compute_features(df)
        assert "stoch_k_14" in features.columns
        assert "stoch_d_14" in features.columns

    def test_compute_features_includes_mfi(self):
        """Feature output should include MFI columns."""
        n = 100
        df = pd.DataFrame({
            "open": [100.0 + i * 0.1 for i in range(n)],
            "high": [105.0 + i * 0.1 for i in range(n)],
            "low": [95.0 + i * 0.1 for i in range(n)],
            "close": [100.0 + i * 0.1 for i in range(n)],
            "volume": [1000.0 + i * 10 for i in range(n)],
        })
        features = self.engine.compute_features(df)
        assert "mfi_14" in features.columns

    def test_compute_features_includes_williams_r(self):
        """Feature output should include Williams %R columns."""
        n = 100
        df = pd.DataFrame({
            "open": [100.0 + i * 0.1 for i in range(n)],
            "high": [105.0 + i * 0.1 for i in range(n)],
            "low": [95.0 + i * 0.1 for i in range(n)],
            "close": [100.0 + i * 0.1 for i in range(n)],
            "volume": [1000.0 + i * 10 for i in range(n)],
        })
        features = self.engine.compute_features(df)
        assert "williams_r_14" in features.columns

    def test_compute_features_includes_cmf(self):
        """Feature output should include CMF columns."""
        n = 100
        df = pd.DataFrame({
            "open": [100.0 + i * 0.1 for i in range(n)],
            "high": [105.0 + i * 0.1 for i in range(n)],
            "low": [95.0 + i * 0.1 for i in range(n)],
            "close": [100.0 + i * 0.1 for i in range(n)],
            "volume": [1000.0 + i * 10 for i in range(n)],
        })
        features = self.engine.compute_features(df)
        assert "cmf_20" in features.columns

    def test_compute_features_returns_many_columns(self):
        """Full feature computation should return many feature columns."""
        n = 200
        df = pd.DataFrame({
            "open": [100.0 + i * 0.1 for i in range(n)],
            "high": [105.0 + i * 0.1 for i in range(n)],
            "low": [95.0 + i * 0.1 for i in range(n)],
            "close": [100.0 + i * 0.1 for i in range(n)],
            "volume": [1000.0 + i * 10 for i in range(n)],
        })
        features = self.engine.compute_features(df)
        assert len(features.columns) > 0
        # Should include key feature groups
        feature_keys = set(features.columns)
        assert "rsi_14" in feature_keys
        assert "macd" in feature_keys
        assert "bb_upper_20" in feature_keys
        assert "atr_14" in feature_keys
