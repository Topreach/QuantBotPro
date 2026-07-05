"""
Shared test fixtures and configuration for the quant-system test suite.
"""

import os
import sys
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Ensure src is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


# =============================================================================
# Fixtures: Configuration
# =============================================================================

@pytest.fixture
def base_config() -> Dict[str, Any]:
    """Default base configuration for testing."""
    return {
        "system": {
            "name": "quant-system-test",
            "environment": "test",
            "log_level": "DEBUG",
        },
        "data": {
            "exchanges": ["binance"],
            "symbols": ["BTC/USDT", "ETH/USDT"],
            "timeframes": ["1m", "5m", "1h"],
            "buffer_size": 1000,
        },
        "execution": {
            "default_slippage_model": "square_root",
            "default_algorithm": "twap",
            "max_slippage_bps": 10,
            "rate_limit_per_second": 10,
        },
        "portfolio": {
            "initial_equity": 100_000.0,
            "max_drawdown_pct": 0.15,
            "max_daily_loss_pct": 0.05,
            "max_weekly_loss_pct": 0.10,
            "max_exposure_pct": 1.0,
            "max_concentration_pct": 0.50,
        },
        "risk": {
            "max_position_size_pct": 0.25,
            "min_confidence": 0.3,
            "regime_uncertainty_penalty": 0.5,
            "crowding_penalty": 0.3,
        },
        "monitoring": {
            "metrics_port": 8000,
            "alert_cooldown_seconds": 900,
            "health_check_interval": 30,
        },
    }


@pytest.fixture
def exchange_config() -> Dict[str, Any]:
    """Exchange connection configuration for testing."""
    return {
        "binance": {
            "api_key": "test_key",
            "api_secret": "test_secret",
            "testnet": True,
            "rate_limit": 10,
        }
    }


# =============================================================================
# Fixtures: Market Data
# =============================================================================

@pytest.fixture
def sample_ohlcv() -> List[Dict[str, Any]]:
    """Sample OHLCV data for testing."""
    import time

    base_time = int(time.time() * 1000) - 100 * 60 * 1000  # 100 candles back
    data = []
    price = 50000.0
    for i in range(100):
        t = base_time + i * 60_000
        price += (i % 3 - 1) * 100  # Simple random walk
        data.append({
            "timestamp": t,
            "open": price,
            "high": price * 1.01,
            "low": price * 0.99,
            "close": price * 1.005,
            "volume": 100.0 + (i % 10) * 10,
        })
    return data


@pytest.fixture
def sample_tick() -> Dict[str, Any]:
    """Sample tick data."""
    return {
        "symbol": "BTC/USDT",
        "timestamp": 1700000000000,
        "price": 50000.0,
        "volume": 1.5,
        "side": "buy",
        "exchange": "binance",
    }


@pytest.fixture
def sample_order_book() -> Dict[str, Any]:
    """Sample order book snapshot."""
    return {
        "symbol": "BTC/USDT",
        "timestamp": 1700000000000,
        "bids": [[50000.0, 10.0], [49900.0, 20.0], [49800.0, 30.0]],
        "asks": [[50100.0, 10.0], [50200.0, 20.0], [50300.0, 30.0]],
        "exchange": "binance",
    }


# =============================================================================
# Fixtures: Strategy & Signals
# =============================================================================

@pytest.fixture
def sample_signal() -> Dict[str, Any]:
    """Sample trading signal."""
    return {
        "strategy": "momentum",
        "symbol": "BTC/USDT",
        "direction": 1,  # 1 = long, -1 = short, 0 = neutral
        "confidence": 0.75,
        "price": 50000.0,
        "timestamp": 1700000000000,
        "metadata": {
            "regime": "trending",
            "z_score": 2.1,
            "expected_return": 0.02,
        },
    }


@pytest.fixture
def sample_positions() -> List[Dict[str, Any]]:
    """Sample open positions."""
    return [
        {
            "strategy": "momentum",
            "symbol": "BTC/USDT",
            "direction": 1,
            "entry_price": 48000.0,
            "current_price": 50000.0,
            "quantity": 0.5,
            "entry_time": 1699000000000,
            "unrealized_pnl": 1000.0,
        },
        {
            "strategy": "mean_reversion",
            "symbol": "ETH/USDT",
            "direction": -1,
            "entry_price": 3200.0,
            "current_price": 3100.0,
            "quantity": 5.0,
            "entry_time": 1699500000000,
            "unrealized_pnl": 500.0,
        },
    ]


# =============================================================================
# Fixtures: Mock Exchange
# =============================================================================

@pytest.fixture
def mock_exchange_client():
    """Create a mock exchange client for testing."""
    mock = AsyncMock()
    mock.create_order = AsyncMock(return_value={
        "id": "test_order_1",
        "symbol": "BTC/USDT",
        "side": "buy",
        "type": "limit",
        "price": 50000.0,
        "amount": 0.5,
        "status": "open",
        "timestamp": 1700000000000,
    })
    mock.cancel_order = AsyncMock(return_value=True)
    mock.get_order = AsyncMock(return_value={
        "id": "test_order_1",
        "symbol": "BTC/USDT",
        "side": "buy",
        "type": "limit",
        "price": 50000.0,
        "amount": 0.5,
        "filled": 0.5,
        "status": "closed",
        "timestamp": 1700000000000,
    })
    mock.get_balance = AsyncMock(return_value={
        "USDT": {"free": 50000.0, "used": 0.0, "total": 50000.0},
        "BTC": {"free": 0.5, "used": 0.0, "total": 0.5},
    })
    mock.get_positions = AsyncMock(return_value=[])
    mock.get_ticker = AsyncMock(return_value={
        "symbol": "BTC/USDT",
        "bid": 50000.0,
        "ask": 50100.0,
        "last": 50050.0,
        "volume": 1000.0,
        "timestamp": 1700000000000,
    })
    return mock


@pytest.fixture
def mock_risk_governor():
    """Create a mock risk governor that allows all trades."""
    mock = MagicMock()
    mock.check.return_value = {"passed": True, "failures": [], "halted": False}
    mock.get_status.return_value = {
        "halted": False,
        "halt_reason": None,
        "peak_equity": 100000.0,
        "current_equity": 100000.0,
        "drawdown_pct": 0.0,
        "daily_loss_pct": 0.0,
        "weekly_loss_pct": 0.0,
    }
    return mock


@pytest.fixture
def mock_position_manager():
    """Create a mock position manager."""
    mock = MagicMock()
    mock.open_position = MagicMock(return_value="pos_1")
    mock.close_position = MagicMock(return_value=None)
    mock.get_position.return_value = {
        "strategy": "momentum",
        "symbol": "BTC/USDT",
        "direction": 1,
        "quantity": 0.5,
        "entry_price": 50000.0,
        "unrealized_pnl": 0.0,
    }
    mock.get_open_positions.return_value = []
    mock.get_position_summary.return_value = {
        "total_positions": 0,
        "total_exposure": 0.0,
        "total_realized_pnl": 0.0,
        "total_unrealized_pnl": 0.0,
    }
    return mock
