"""
Tests for Portfolio Routes
===========================
Tests for GET /api/v1/portfolio endpoints including summary, holdings,
allocation breakdown, and history.

Uses FastAPI TestClient with mocked engine components (allocator,
position_manager) to avoid real trading engine dependencies.
"""

from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.middleware import get_current_user
from api.routes.portfolio import router


@pytest.fixture
def mock_current_user():
    async def _user():
        return {"user_id": "test_user", "role": "admin", "api_key": "test_key"}
    return _user


@pytest.fixture
def client(mock_components, mock_current_user) -> TestClient:
    """Create a FastAPI TestClient with mocked engine components in app.state."""
    app = FastAPI()
    app.dependency_overrides[get_current_user] = mock_current_user
    app.include_router(router, prefix="/api/v1/portfolio")

    # Inject mock components into app.state
    app.state.allocator = mock_components["allocator"]
    app.state.position_manager = mock_components["position_manager"]
    app.state.initial_capital = mock_components["initial_capital"]

    return TestClient(app)


# ---------------------------------------------------------------------------
# Mock data
# ---------------------------------------------------------------------------

class MockPosition:
    """Mock position object matching PositionManager position interface."""

    def __init__(
        self,
        symbol: str = "BTC/USDT",
        quantity: float = 1.0,
        entry_price: float = 50000.0,
        current_price: float = 52000.0,
        total_pnl: float = 2000.0,
        realized_pnl: float = 500.0,
        strategy: str = "momentum",
        entry_time: Any = None,
        exit_time: Any = None,
    ):
        self.symbol = symbol
        self.quantity = quantity
        self.entry_price = entry_price
        self.current_price = current_price
        self.total_pnl = total_pnl
        self.realized_pnl = realized_pnl
        self.strategy = strategy
        self.entry_time = entry_time or 1000000
        self.exit_time = exit_time


def _make_mock_allocator() -> MagicMock:
    """Create a mock allocator with realistic return values."""
    allocator = MagicMock()
    allocator.get_total_exposure.return_value = 25000.0
    allocator.get_net_exposure.return_value = 25000.0
    allocator.get_exposure_ratio.return_value = 0.5
    allocator.get_allocation_report.return_value = {
        "capital": 50000.0,
        "total_exposure": 25000.0,
        "net_exposure": 25000.0,
        "exposure_ratio": 0.5,
        "n_active_positions": 2,
        "positions": {
            "momentum_btc": {
                "strategy": "momentum",
                "symbol": "BTC/USDT",
                "direction": 1,
                "size_usdt": 15000.0,
                "size_abs": 15000.0,
                "confidence": 0.8,
                "weight": 0.6,
                "expected_return": 0.15,
                "expected_risk": 0.08,
            },
            "mean_reversion_eth": {
                "strategy": "mean_reversion",
                "symbol": "ETH/USDT",
                "direction": 1,
                "size_usdt": 10000.0,
                "size_abs": 10000.0,
                "confidence": 0.6,
                "weight": 0.4,
                "expected_return": 0.10,
                "expected_risk": 0.12,
            },
        },
    }
    return allocator


def _make_mock_position_manager() -> MagicMock:
    """Create a mock position manager with realistic return values."""
    pm = MagicMock()

    open_pos = MockPosition(
        symbol="BTC/USDT",
        quantity=0.5,
        entry_price=50000.0,
        current_price=52000.0,
        total_pnl=1000.0,
        realized_pnl=0.0,
        strategy="momentum",
    )
    closed_pos = MockPosition(
        symbol="ETH/USDT",
        quantity=2.0,
        entry_price=3000.0,
        current_price=3200.0,
        total_pnl=400.0,
        realized_pnl=400.0,
        strategy="mean_reversion",
        entry_time=1000000,
        exit_time=2000000,
    )

    pm.get_open_positions.return_value = [open_pos]
    pm.get_closed_positions.return_value = [closed_pos]
    pm.get_total_realized_pnl.return_value = 400.0
    pm.get_total_unrealized_pnl.return_value = 1000.0
    pm.get_total_exposure.return_value = 25000.0

    return pm


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_components() -> Dict[str, Any]:
    """Create mock engine components."""
    return {
        "allocator": _make_mock_allocator(),
        "position_manager": _make_mock_position_manager(),
        "initial_capital": 50000.0,
    }


@pytest.fixture
def client(mock_components) -> TestClient:
    """Create a FastAPI TestClient with mocked engine components in app.state."""
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/portfolio")

    # Inject mock components into app.state
    app.state.allocator = mock_components["allocator"]
    app.state.position_manager = mock_components["position_manager"]
    app.state.initial_capital = mock_components["initial_capital"]

    return TestClient(app)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestPortfolioSummary:
    """Tests for GET /api/v1/portfolio."""

    def test_summary_success(self, client: TestClient):
        """Should return 200 with full PortfolioSummary."""
        response = client.get("/api/v1/portfolio")
        assert response.status_code == 200
        data = response.json()

        # Core fields
        assert data["total_equity"] == 51400.0  # 50000 + 400 + 1000
        assert data["initial_capital"] == 50000.0
        assert data["total_exposure"] == 25000.0
        assert data["net_exposure"] == 25000.0
        assert data["exposure_ratio"] == 0.5
        assert data["buying_power"] == 26400.0  # 51400 - 25000

        # P&L fields
        assert data["total_unrealized_pnl"] == 1000.0
        assert data["total_realized_pnl"] == 400.0
        assert data["total_pnl"] == 1400.0
        assert data["total_return_pct"] == pytest.approx(2.8)  # 1400/50000*100

        # Position counts
        assert data["n_open_positions"] == 1
        assert data["n_closed_positions"] == 1

        # Optional fields
        assert data["n_assets"] == 2  # BTC/USDT + ETH/USDT
        assert data["n_strategies"] == 2  # momentum + mean_reversion
        assert 0.0 <= data["diversification_score"] <= 1.0
        assert data["top_asset_concentration"] >= 0.0
        assert isinstance(data["rebalancing_suggestions"], list)

    def test_summary_empty_positions(self, client: TestClient, mock_components):
        """Should handle empty positions gracefully."""
        pm = mock_components["position_manager"]
        pm.get_open_positions.return_value = []
        pm.get_closed_positions.return_value = []
        pm.get_total_realized_pnl.return_value = 0.0
        pm.get_total_unrealized_pnl.return_value = 0.0

        response = client.get("/api/v1/portfolio")
        assert response.status_code == 200
        data = response.json()

        assert data["total_equity"] == 50000.0
        assert data["n_open_positions"] == 0
        assert data["n_closed_positions"] == 0
        assert data["n_assets"] == 0
        assert data["n_strategies"] == 0
        assert data["diversification_score"] == 0.5

    def test_summary_negative_pnl(self, client: TestClient, mock_components):
        """Should handle negative P&L correctly."""
        pm = mock_components["position_manager"]
        pm.get_total_realized_pnl.return_value = -500.0
        pm.get_total_unrealized_pnl.return_value = -1000.0

        response = client.get("/api/v1/portfolio")
        assert response.status_code == 200
        data = response.json()

        assert data["total_pnl"] == -1500.0
        assert data["total_equity"] == 48500.0  # 50000 - 1500
        assert data["total_return_pct"] == pytest.approx(-3.0)

    def test_summary_zero_initial_capital(self, client: TestClient, mock_components):
        """Should handle zero initial capital without division errors."""
        client.app.state.initial_capital = 0.0

        response = client.get("/api/v1/portfolio")
        assert response.status_code == 200
        data = response.json()

        assert data["initial_capital"] == 0.0
        assert data["total_return_pct"] == 0.0  # No division by zero


class TestPortfolioHoldings:
    """Tests for GET /api/v1/portfolio/holdings."""

    def test_holdings_success(self, client: TestClient):
        """Should return 200 with list of holdings."""
        response = client.get("/api/v1/portfolio/holdings")
        assert response.status_code == 200
        data = response.json()

        assert isinstance(data, list)
        assert len(data) == 1  # One open position

        holding = data[0]
        assert holding["asset"] == "BTC/USDT"
        assert holding["symbol"] == "BTC/USDT"
        assert holding["amount"] == 0.5
        assert holding["value_usdt"] == 26000.0
        assert holding["pnl"] == 1000.0
        assert holding["pnl_pct"] == pytest.approx(4.0)

    def test_holdings_empty(self, client: TestClient, mock_components):
        """Should return empty list when no open positions."""
        pm = mock_components["position_manager"]
        pm.get_open_positions.return_value = []

        response = client.get("/api/v1/portfolio/holdings")
        assert response.status_code == 200
        assert response.json() == []


class TestAllocationBreakdown:
    """Tests for GET /api/v1/portfolio/allocation."""

    def test_allocation_success(self, client: TestClient):
        """Should return 200 with AllocationResponse."""
        response = client.get("/api/v1/portfolio/allocation")
        assert response.status_code == 200
        data = response.json()

        # Top-level fields
        assert data["capital"] == 50000.0
        assert data["total_exposure"] == 25000.0
        assert data["net_exposure"] == 25000.0
        assert data["exposure_ratio"] == 0.5
        assert data["n_active_positions"] == 2

        # Allocations is a dict keyed by strategy name
        assert "momentum_btc" in data["allocations"]
        assert "mean_reversion_eth" in data["allocations"]

        btc = data["allocations"]["momentum_btc"]
        assert btc["strategy"] == "momentum"
        assert btc["symbol"] == "BTC/USDT"
        assert btc["direction"] == 1
        assert btc["size_usdt"] == 15000.0
        assert btc["size_abs"] == 15000.0
        assert btc["confidence"] == 0.8
        assert btc["weight"] == 0.6
        assert btc["expected_return"] == 0.15
        assert btc["expected_risk"] == 0.08

    def test_allocation_empty(self, client: TestClient, mock_components):
        """Should handle empty allocation report."""
        allocator = mock_components["allocator"]
        allocator.get_allocation_report.return_value = {
            "capital": 50000.0,
            "total_exposure": 0.0,
            "net_exposure": 0.0,
            "exposure_ratio": 0.0,
            "n_active_positions": 0,
            "positions": {},
        }

        response = client.get("/api/v1/portfolio/allocation")
        assert response.status_code == 200
        data = response.json()

        assert data["total_exposure"] == 0.0
        assert data["n_active_positions"] == 0
        assert data["allocations"] == {}


class TestPortfolioHistory:
    """Tests for GET /api/v1/portfolio/history."""

    def test_history_success(self, client: TestClient):
        """Should return 200 with PortfolioHistoryResponse."""
        response = client.get("/api/v1/portfolio/history")
        assert response.status_code == 200
        data = response.json()

        assert "points" in data
        assert "interval" in data
        assert data["interval"] == "1h"

        # Should have at least 2 points: one from closed positions + current
        points = data["points"]
        assert len(points) >= 2

        # Each point should have required fields
        for point in points:
            assert "timestamp" in point
            assert "equity" in point
            assert "exposure" in point
            assert "pnl" in point
            # Timestamp should be int (Unix ms)
            assert isinstance(point["timestamp"], int)

        # Last point should be current state
        last = points[-1]
        assert last["equity"] == 51400.0  # 50000 + 400 + 1000
        assert last["pnl"] == 1400.0

    def test_history_with_limit(self, client: TestClient):
        """Should respect the limit parameter."""
        response = client.get("/api/v1/portfolio/history?limit=1")
        assert response.status_code == 200
        data = response.json()

        assert len(data["points"]) == 1

    def test_history_empty_closed(self, client: TestClient, mock_components):
        """Should still return current state even with no closed positions."""
        pm = mock_components["position_manager"]
        pm.get_closed_positions.return_value = []

        response = client.get("/api/v1/portfolio/history")
        assert response.status_code == 200
        data = response.json()

        # Should have at least the current state point
        assert len(data["points"]) >= 1
        last = data["points"][-1]
        assert last["equity"] == 51400.0
class TestPortfolioRoutesErrorHandling:
    """Tests for error handling in portfolio routes."""

    def _make_client_without_error_raise(self, components: Dict[str, Any]) -> TestClient:
        """Create a TestClient that doesn't re-raise server exceptions."""
        app = FastAPI()
        app.dependency_overrides[get_current_user] = lambda: {"user_id": "test", "role": "admin", "api_key": "test"}
        app.include_router(router, prefix="/api/v1/portfolio")
        # Only set components that exist (some may be deleted for error tests)
        if "allocator" in components:
            app.state.allocator = components["allocator"]
        if "position_manager" in components:
            app.state.position_manager = components["position_manager"]
        app.state.initial_capital = components.get("initial_capital", 10000.0)
        return TestClient(app, raise_server_exceptions=False)

    def test_missing_allocator(self, mock_components):
        """Should handle missing allocator gracefully (returns 500)."""
        components = dict(mock_components)  # Copy to avoid modifying fixture
        del components["allocator"]
        client = self._make_client_without_error_raise(components)

        response = client.get("/api/v1/portfolio")
        assert response.status_code == 500

    def test_missing_position_manager(self, mock_components):
        """Should handle missing position manager gracefully (returns 500)."""
        components = dict(mock_components)  # Copy to avoid modifying fixture
        del components["position_manager"]
        client = self._make_client_without_error_raise(components)

        # Use /api/v1/portfolio/holdings which requires position_manager
        response = client.get("/api/v1/portfolio/holdings")
        assert response.status_code == 500

    def test_allocator_raises(self, mock_components):
        """Should handle allocator exceptions gracefully (returns 500)."""
        components = mock_components
        allocator = components["allocator"]
        allocator.get_total_exposure.side_effect = RuntimeError("Allocator error")
        client = self._make_client_without_error_raise(components)

        response = client.get("/api/v1/portfolio")
        assert response.status_code == 500

    def test_position_manager_raises(self, mock_components):
        """Should handle position manager exceptions gracefully (returns 500)."""
        components = mock_components
        pm = components["position_manager"]
        pm.get_open_positions.side_effect = RuntimeError("PM error")
        client = self._make_client_without_error_raise(components)

        response = client.get("/api/v1/portfolio/holdings")
        assert response.status_code == 500
        response = client.get("/api/v1/portfolio/holdings")
        assert response.status_code == 500
