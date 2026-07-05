"""
Tests for Risk Routes
=====================
Tests for GET /api/v1/risk endpoints including risk check, limits,
status, analytics, and PUT /api/v1/risk/limits for updating limits.

Uses FastAPI TestClient with a mocked RiskGovernor to avoid real
trading engine dependencies.
"""

from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.routes.risk import router


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_risk_governor() -> MagicMock:
    """Create a mock RiskGovernor with realistic return values."""
    rg = MagicMock()

    # --- check() return value ---
    rg.check.return_value = {
        "passed": True,
        "trading_halted": False,
        "halt_reason": None,
        "n_critical": 0,
        "n_high": 0,
        "checks": {
            "max_drawdown": {
                "passed": True,
                "current": 0.05,
                "limit": 0.25,
                "reason": None,
                "severity": "INFO",
            },
            "daily_loss": {
                "passed": True,
                "current": 0.02,
                "limit": 0.10,
                "reason": None,
                "severity": "INFO",
            },
            "max_exposure": {
                "passed": True,
                "current": 0.30,
                "limit": 0.80,
                "reason": None,
                "severity": "INFO",
            },
        },
    }

    # --- get_status() return value ---
    rg.get_status.return_value = {
        "trading_halted": False,
        "halt_reason": None,
        "halt_time": None,
        "peak_equity": 100000.0,
        "n_breaches": 0,
        "recent_breaches": [],
    }

    # --- get_analytics() return value ---
    rg.get_analytics.return_value = {
        "var_95": -0.021,
        "var_99": -0.035,
        "cvar_95": -0.028,
        "cvar_99": -0.042,
        "sharpe_ratio": 1.5,
        "sortino_ratio": 2.1,
        "current_drawdown": 0.05,
        "return_stats": {
            "count": 100,
            "mean": 0.001,
            "std": 0.02,
            "min": -0.05,
            "max": 0.06,
            "skewness": 0.1,
            "kurtosis": 3.0,
        },
        "daily_risk_score": 0.3,
        "risk_level": "low",
        "n_breaches": 0,
        "leverage_current": 0.0,
        "leverage_max": 3.0,
        "correlations": [
            {"pair": "BTC/USDT-ETH/USDT", "value": 0.65},
        ],
    }

    # --- Attributes used by get_risk_limits() ---
    rg.peak_equity = 100000.0
    rg.equity_snapshots = [
        {"equity": 95000.0, "exposure": 30000.0, "timestamp": 1000000},
        {"equity": 96000.0, "exposure": 28000.0, "timestamp": 2000000},
        {"equity": 97000.0, "exposure": 25000.0, "timestamp": 3000000},
    ]
    rg.daily_start_equity = 100000.0
    rg.weekly_start_equity = 100000.0
    rg.max_drawdown = 0.25
    rg.daily_loss_limit = 0.10
    rg.weekly_loss_limit = 0.20
    rg.max_exposure = 0.80
    rg.max_position_pct = 0.20
    rg.max_leverage = 3.0
    rg.trading_halted = False
    rg.halt_reason = None

    return rg


@pytest.fixture
def mock_risk_governor_halted() -> MagicMock:
    """Create a mock RiskGovernor in halted state with breaches."""
    rg = MagicMock()

    rg.check.return_value = {
        "passed": False,
        "trading_halted": True,
        "halt_reason": "max_drawdown exceeded",
        "n_critical": 1,
        "n_high": 2,
        "checks": {
            "max_drawdown": {
                "passed": False,
                "current": 0.28,
                "limit": 0.25,
                "reason": "Drawdown 28% exceeds limit of 25%",
                "severity": "CRITICAL",
            },
            "daily_loss": {
                "passed": False,
                "current": 0.12,
                "limit": 0.10,
                "reason": "Daily loss 12% exceeds limit of 10%",
                "severity": "HIGH",
            },
            "max_exposure": {
                "passed": False,
                "current": 0.90,
                "limit": 0.80,
                "reason": "Exposure 90% exceeds limit of 80%",
                "severity": "HIGH",
            },
        },
    }

    rg.get_status.return_value = {
        "trading_halted": True,
        "halt_reason": "max_drawdown exceeded",
        "halt_time": 3000000.0,
        "peak_equity": 100000.0,
        "n_breaches": 3,
        "recent_breaches": [
            {"time": 3000000.0, "reason": "max_drawdown exceeded", "type": "drawdown"},
            {"time": 2900000.0, "reason": "daily_loss exceeded", "type": "daily_loss"},
            {"time": 2800000.0, "reason": "max_exposure exceeded", "type": "exposure"},
        ],
    }

    rg.get_analytics.return_value = {
        "var_95": -0.035,
        "var_99": -0.055,
        "cvar_95": -0.045,
        "cvar_99": -0.065,
        "sharpe_ratio": 0.5,
        "sortino_ratio": 0.8,
        "current_drawdown": 0.28,
        "return_stats": {
            "count": 50,
            "mean": -0.002,
            "std": 0.035,
            "min": -0.08,
            "max": 0.04,
            "skewness": -0.5,
            "kurtosis": 4.0,
        },
        "daily_risk_score": 0.85,
        "risk_level": "high",
        "n_breaches": 3,
        "leverage_current": 2.5,
        "leverage_max": 3.0,
        "correlations": [
            {"pair": "BTC/USDT-ETH/USDT", "value": 0.72},
            {"pair": "BTC/USDT-SOL/USDT", "value": 0.58},
        ],
    }

    rg.peak_equity = 100000.0
    rg.equity_snapshots = [
        {"equity": 72000.0, "exposure": 65000.0, "timestamp": 3000000},
    ]
    rg.daily_start_equity = 100000.0
    rg.weekly_start_equity = 100000.0
    rg.max_drawdown = 0.25
    rg.daily_loss_limit = 0.10
    rg.weekly_loss_limit = 0.20
    rg.max_exposure = 0.80
    rg.max_position_pct = 0.20
    rg.max_leverage = 3.0
    rg.trading_halted = True
    rg.halt_reason = "max_drawdown exceeded"

    return rg


@pytest.fixture
def client(mock_risk_governor) -> TestClient:
    """Create a FastAPI TestClient with a mocked RiskGovernor in app.state."""
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/risk")

    # Inject mock components into app.state
    app.state.risk_governor = mock_risk_governor
    app.state.current_equity = 97000.0
    app.state.current_exposure = 25000.0
    app.state.position_manager = MagicMock()
    app.state.position_manager.get_all_positions.return_value = {
        "momentum_btc": {"symbol": "BTC/USDT", "quantity": 0.5, "current_price": 52000.0},
    }

    return TestClient(app)


@pytest.fixture
def client_halted(mock_risk_governor_halted) -> TestClient:
    """Create a TestClient with a halted RiskGovernor."""
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/risk")

    app.state.risk_governor = mock_risk_governor_halted
    app.state.current_equity = 72000.0
    app.state.current_exposure = 65000.0
    app.state.position_manager = MagicMock()
    app.state.position_manager.get_all_positions.return_value = {}

    return TestClient(app)


@pytest.fixture
def client_no_position_manager(mock_risk_governor) -> TestClient:
    """Create a TestClient without a position_manager (graceful fallback)."""
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/risk")

    app.state.risk_governor = mock_risk_governor
    app.state.current_equity = 97000.0
    app.state.current_exposure = 25000.0
    # No position_manager set — should not crash

    return TestClient(app)


# ---------------------------------------------------------------------------
# Tests for GET /api/v1/risk/check
# ---------------------------------------------------------------------------


class TestRiskCheck:
    """Tests for GET /api/v1/risk/check."""

    def test_check_success(self, client: TestClient):
        """Should return 200 with all checks passed."""
        resp = client.get("/api/v1/risk/check")
        assert resp.status_code == 200
        data = resp.json()

        assert data["passed"] is True
        assert data["trading_halted"] is False
        assert data["halt_reason"] is None
        assert data["n_critical"] == 0
        assert data["n_high"] == 0

        # Verify checks dict structure
        checks = data["checks"]
        assert isinstance(checks, dict)
        assert "max_drawdown" in checks
        assert "daily_loss" in checks
        assert "max_exposure" in checks

        # Verify a single check item
        dd_check = checks["max_drawdown"]
        assert dd_check["passed"] is True
        assert dd_check["current"] == 0.05
        assert dd_check["limit"] == 0.25
        assert dd_check["severity"] == "INFO"

    def test_check_halted(self, client_halted: TestClient):
        """Should return 200 with failures when trading is halted."""
        resp = client_halted.get("/api/v1/risk/check")
        assert resp.status_code == 200
        data = resp.json()

        assert data["passed"] is False
        assert data["trading_halted"] is True
        assert data["halt_reason"] == "max_drawdown exceeded"
        assert data["n_critical"] == 1
        assert data["n_high"] == 2

        # Verify failing checks
        dd_check = data["checks"]["max_drawdown"]
        assert dd_check["passed"] is False
        assert dd_check["current"] == 0.28
        assert dd_check["limit"] == 0.25
        assert dd_check["severity"] == "CRITICAL"
        assert "Drawdown 28%" in dd_check["reason"]

    def test_check_no_position_manager(self, client_no_position_manager: TestClient):
        """Should not crash when position_manager is missing from app.state."""
        resp = client_no_position_manager.get("/api/v1/risk/check")
        assert resp.status_code == 200
        data = resp.json()
        assert data["passed"] is True


# ---------------------------------------------------------------------------
# Tests for GET /api/v1/risk/limits
# ---------------------------------------------------------------------------


class TestRiskLimits:
    """Tests for GET /api/v1/risk/limits."""

    def test_limits_success(self, client: TestClient):
        """Should return 200 with all risk limits."""
        resp = client.get("/api/v1/risk/limits")
        assert resp.status_code == 200
        data = resp.json()

        assert data["trading_halted"] is False
        assert data["peak_equity"] == 100000.0

        limits = data["limits"]
        assert isinstance(limits, list)
        assert len(limits) == 6

        # Build a name->item map for easy assertion
        limits_map = {lim["name"]: lim for lim in limits}

        # max_drawdown: current = (100000 - 97000) / 100000 = 0.03
        dd = limits_map["max_drawdown"]
        assert dd["current_value"] == pytest.approx(0.03, abs=0.001)
        assert dd["limit_value"] == 0.25
        assert dd["unit"] == "ratio"

        # daily_loss_limit: current = (100000 - 97000) / 100000 = 0.03
        dl = limits_map["daily_loss_limit"]
        assert dl["current_value"] == pytest.approx(0.03, abs=0.001)
        assert dl["limit_value"] == 0.10
        assert dl["unit"] == "ratio"

        # weekly_loss_limit: current = (100000 - 97000) / 100000 = 0.03
        wl = limits_map["weekly_loss_limit"]
        assert wl["current_value"] == pytest.approx(0.03, abs=0.001)
        assert wl["limit_value"] == 0.20
        assert wl["unit"] == "ratio"

        # max_exposure: current = raw exposure from latest snapshot
        me = limits_map["max_exposure"]
        assert me["current_value"] == 25000.0
        assert me["limit_value"] == 0.80
        assert me["unit"] == "ratio"

        # max_position_pct
        mp = limits_map["max_position_pct"]
        assert mp["current_value"] == 0.20
        assert mp["limit_value"] == 0.20
        assert mp["unit"] == "ratio"

        # max_leverage: current = exposure / equity = 25000 / 97000 ≈ 0.2577
        ml = limits_map["max_leverage"]
        assert ml["current_value"] == pytest.approx(25000.0 / 97000.0, abs=0.001)
        assert ml["limit_value"] == 3.0
        assert ml["unit"] == "x"

    def test_limits_halted(self, client_halted: TestClient):
        """Should return halted state in limits response."""
        resp = client_halted.get("/api/v1/risk/limits")
        assert resp.status_code == 200
        data = resp.json()

        assert data["trading_halted"] is True
        assert data["peak_equity"] == 100000.0

        limits_map = {lim["name"]: lim for lim in data["limits"]}

        # When halted, current drawdown = (100000 - 72000) / 100000 = 0.28
        dd = limits_map["max_drawdown"]
        assert dd["current_value"] == pytest.approx(0.28, abs=0.001)
        assert dd["limit_value"] == 0.25

        # max_exposure: current = raw exposure from latest snapshot
        me = limits_map["max_exposure"]
        assert me["current_value"] == 65000.0


# ---------------------------------------------------------------------------
# Tests for PUT /api/v1/risk/limits
# ---------------------------------------------------------------------------


class TestUpdateLimit:
    """Tests for PUT /api/v1/risk/limits."""

    def test_update_limit_success(self, client: TestClient, mock_risk_governor):
        """Should return 200 with updated limit item."""
        resp = client.put(
            "/api/v1/risk/limits",
            json={
                "limit_name": "max_drawdown",
                "new_value": 0.20,
                "authorized_by": "admin",
            },
        )
        assert resp.status_code == 200
        data = resp.json()

        assert data["name"] == "max_drawdown"
        assert data["current_value"] == 0.20
        assert data["limit_value"] == 0.20
        assert data["unit"] == "ratio"

        # Verify setattr was called on the risk governor
        assert mock_risk_governor.max_drawdown == 0.20

    def test_update_limit_unknown(self, client: TestClient):
        """Should return 404 for unknown limit name."""
        resp = client.put(
            "/api/v1/risk/limits",
            json={
                "limit_name": "nonexistent_limit",
                "new_value": 0.5,
                "authorized_by": "admin",
            },
        )
        assert resp.status_code == 404

    def test_update_limit_daily_loss(self, client: TestClient, mock_risk_governor):
        """Should update daily_loss_limit."""
        resp = client.put(
            "/api/v1/risk/limits",
            json={
                "limit_name": "daily_loss_limit",
                "new_value": 0.05,
                "authorized_by": "risk_manager",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["name"] == "daily_loss_limit"
        assert data["current_value"] == 0.05
        assert mock_risk_governor.daily_loss_limit == 0.05

    def test_update_limit_missing_authorized_by(self, client: TestClient):
        """Should return 422 when authorized_by is missing."""
        resp = client.put(
            "/api/v1/risk/limits",
            json={
                "limit_name": "max_drawdown",
                "new_value": 0.20,
                # missing authorized_by
            },
        )
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# Tests for GET /api/v1/risk/status
# ---------------------------------------------------------------------------


class TestRiskStatus:
    """Tests for GET /api/v1/risk/status."""

    def test_status_success(self, client: TestClient):
        """Should return 200 with risk status."""
        resp = client.get("/api/v1/risk/status")
        assert resp.status_code == 200
        data = resp.json()

        assert data["trading_halted"] is False
        assert data["halt_reason"] is None
        assert data["halt_time"] is None
        assert data["peak_equity"] == 100000.0
        assert data["n_breaches"] == 0
        assert data["recent_breaches"] == []

    def test_status_halted(self, client_halted: TestClient):
        """Should return halted status with breaches."""
        resp = client_halted.get("/api/v1/risk/status")
        assert resp.status_code == 200
        data = resp.json()

        assert data["trading_halted"] is True
        assert data["halt_reason"] == "max_drawdown exceeded"
        assert data["halt_time"] == 3000000.0
        assert data["peak_equity"] == 100000.0
        assert data["n_breaches"] == 3

        breaches = data["recent_breaches"]
        assert len(breaches) == 3

        # Verify breach item structure
        b0 = breaches[0]
        assert b0["time"] == 3000000.0
        assert b0["reason"] == "max_drawdown exceeded"
        assert b0["type"] == "drawdown"

        b1 = breaches[1]
        assert b1["time"] == 2900000.0
        assert b1["reason"] == "daily_loss exceeded"
        assert b1["type"] == "daily_loss"


# ---------------------------------------------------------------------------
# Tests for GET /api/v1/risk/analytics
# ---------------------------------------------------------------------------


class TestRiskAnalytics:
    """Tests for GET /api/v1/risk/analytics."""

    def test_analytics_success(self, client: TestClient):
        """Should return 200 with comprehensive risk analytics."""
        resp = client.get("/api/v1/risk/analytics")
        assert resp.status_code == 200
        data = resp.json()

        # VaR / CVaR
        assert data["var_95"] == -0.021
        assert data["var_99"] == -0.035
        assert data["cvar_95"] == -0.028
        assert data["cvar_99"] == -0.042

        # Ratios
        assert data["sharpe_ratio"] == 1.5
        assert data["sortino_ratio"] == 2.1

        # Drawdown
        assert data["current_drawdown"] == 0.05

        # Return stats
        rs = data["return_stats"]
        assert rs["count"] == 100
        assert rs["mean"] == 0.001
        assert rs["std"] == 0.02
        assert rs["min"] == -0.05
        assert rs["max"] == 0.06
        assert rs["skewness"] == 0.1
        assert rs["kurtosis"] == 3.0

        # Enhanced fields
        assert data["daily_risk_score"] == 0.3
        assert data["risk_level"] == "low"
        assert data["n_breaches"] == 0
        assert data["leverage_current"] == 0.0
        assert data["leverage_max"] == 3.0
        assert data["trading_halted"] is False

        # Correlations
        corrs = data["correlations"]
        assert len(corrs) == 1
        assert corrs[0]["pair"] == "BTC/USDT-ETH/USDT"
        assert corrs[0]["value"] == 0.65

    def test_analytics_halted(self, client_halted: TestClient):
        """Should return analytics with halted state."""
        resp = client_halted.get("/api/v1/risk/analytics")
        assert resp.status_code == 200
        data = resp.json()

        assert data["trading_halted"] is True
        assert data["halt_reason"] == "max_drawdown exceeded"
        assert data["daily_risk_score"] == 0.85
        assert data["risk_level"] == "high"
        assert data["n_breaches"] == 3
        assert data["leverage_current"] == 2.5
        assert data["current_drawdown"] == 0.28

        # Correlations
        corrs = data["correlations"]
        assert len(corrs) == 2

    def test_analytics_return_stats_structure(self, client: TestClient):
        """Should return return_stats with all required fields."""
        resp = client.get("/api/v1/risk/analytics")
        assert resp.status_code == 200
        data = resp.json()

        rs = data["return_stats"]
        required_fields = ["count", "mean", "std", "min", "max", "skewness", "kurtosis"]
        for field in required_fields:
            assert field in rs, f"Missing return_stats field: {field}"


# ---------------------------------------------------------------------------
# Tests for error handling
# ---------------------------------------------------------------------------


class TestRiskRoutesErrorHandling:
    """Tests for error handling in risk routes."""

    def _make_client(self, app: FastAPI) -> TestClient:
        """Create a TestClient that doesn't re-raise server exceptions."""
        return TestClient(app, raise_server_exceptions=False)

    def test_missing_risk_governor(self):
        """Should handle missing risk_governor gracefully (returns 500)."""
        app = FastAPI()
        app.include_router(router, prefix="/api/v1/risk")
        # No risk_governor set
        client = self._make_client(app)

        resp = client.get("/api/v1/risk/check")
        # FastAPI returns 500 for unhandled AttributeError when risk_governor is None
        assert resp.status_code == 500

    def test_risk_governor_check_raises(self, mock_risk_governor):
        """Should handle exceptions from risk_governor.check() (returns 500)."""
        app = FastAPI()
        app.include_router(router, prefix="/api/v1/risk")
        app.state.risk_governor = mock_risk_governor
        app.state.current_equity = 10000.0
        app.state.current_exposure = 0.0

        mock_risk_governor.check.side_effect = RuntimeError("check failed")
        client = self._make_client(app)

        resp = client.get("/api/v1/risk/check")
        assert resp.status_code == 500

    def test_risk_governor_get_status_raises(self, mock_risk_governor):
        """Should handle exceptions from risk_governor.get_status() (returns 500)."""
        app = FastAPI()
        app.include_router(router, prefix="/api/v1/risk")
        app.state.risk_governor = mock_risk_governor

        mock_risk_governor.get_status.side_effect = RuntimeError("status failed")
        client = self._make_client(app)

        resp = client.get("/api/v1/risk/status")
        assert resp.status_code == 500

    def test_risk_governor_get_analytics_raises(self, mock_risk_governor):
        """Should handle exceptions from risk_governor.get_analytics() (returns 500)."""
        app = FastAPI()
        app.include_router(router, prefix="/api/v1/risk")
        app.state.risk_governor = mock_risk_governor

        mock_risk_governor.get_analytics.side_effect = RuntimeError("analytics failed")
        client = self._make_client(app)

        resp = client.get("/api/v1/risk/analytics")
        assert resp.status_code == 500

    def test_update_limit_raises(self, mock_risk_governor):
        """Should handle exceptions from update_risk_limit (returns 500)."""
        app = FastAPI()
        app.include_router(router, prefix="/api/v1/risk")
        app.state.risk_governor = mock_risk_governor

        # Use a custom object instead of MagicMock for the risk_governor
        # so that setattr() can be intercepted via __setattr__
        class RaisingGovernor:
            def __setattr__(self, name, val):
                if name == "max_drawdown":
                    raise RuntimeError("cannot update")
                return object.__setattr__(self, name, val)

        app.state.risk_governor = RaisingGovernor()
        client = self._make_client(app)

        resp = client.put(
            "/api/v1/risk/limits",
            json={
                "limit_name": "max_drawdown",
                "new_value": 0.20,
                "authorized_by": "admin",
            },
        )
        assert resp.status_code == 500


# ---------------------------------------------------------------------------
# Tests for response model validation
# ---------------------------------------------------------------------------


class TestRiskResponseModels:
    """Verify that response models match the expected schema."""

    def test_check_response_all_fields(self, client: TestClient):
        """Should include all RiskCheckResponse fields."""
        resp = client.get("/api/v1/risk/check")
        data = resp.json()

        expected_fields = {"passed", "trading_halted", "halt_reason", "n_critical", "n_high", "checks"}
        assert expected_fields.issubset(data.keys()), f"Missing fields: {expected_fields - data.keys()}"

    def test_limits_response_all_fields(self, client: TestClient):
        """Should include all RiskLimitsResponse fields."""
        resp = client.get("/api/v1/risk/limits")
        data = resp.json()

        expected_fields = {"limits", "trading_halted", "peak_equity"}
        assert expected_fields.issubset(data.keys())

    def test_status_response_all_fields(self, client: TestClient):
        """Should include all RiskStatusResponse fields."""
        resp = client.get("/api/v1/risk/status")
        data = resp.json()

        expected_fields = {
            "trading_halted", "halt_reason", "halt_time", "peak_equity",
            "n_breaches", "recent_breaches",
        }
        assert expected_fields.issubset(data.keys())

    def test_analytics_response_all_fields(self, client: TestClient):
        """Should include all RiskAnalyticsResponse fields."""
        resp = client.get("/api/v1/risk/analytics")
        data = resp.json()

        expected_fields = {
            "var_95", "var_99", "cvar_95", "cvar_99",
            "sharpe_ratio", "sortino_ratio",
            "current_drawdown", "return_stats",
            "trading_halted", "halt_reason",
            "daily_risk_score", "risk_level",
            "n_breaches", "leverage_current", "leverage_max",
            "correlations",
        }
        assert expected_fields.issubset(data.keys()), f"Missing fields: {expected_fields - data.keys()}"
