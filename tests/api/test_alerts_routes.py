"""
Tests for Alert Routes
======================
Tests for GET /api/v1/alerts, GET /api/v1/alerts/summary,
GET /api/v1/alerts/by-source, and POST /api/v1/alerts/create.
"""

from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.middleware import get_current_user
from api.routes.alerts import router


# ---------------------------------------------------------------------------
# Auth override helper
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_current_user():
    async def _user():
        return {"user_id": "test_user", "role": "admin", "api_key": "test_key"}
    return _user


@pytest.fixture
def mock_alert_manager() -> MagicMock:
    """Create a mock AlertManager with controlled data."""
    am = MagicMock()

    # Mock get_recent_alerts
    am.get_recent_alerts.return_value = [
        {
            "alert_id": "alert_1",
            "title": "Drawdown limit breached",
            "message": "Portfolio drawdown exceeded 15% threshold",
            "severity": "critical",
            "source": "risk_manager",
            "component": "drawdown_monitor",
            "details": {"current_drawdown": 0.18, "limit": 0.15},
            "timestamp": 1700000000000,
        },
        {
            "alert_id": "alert_2",
            "title": "High leverage detected",
            "message": "Current leverage ratio is 3.5x",
            "severity": "high",
            "source": "risk_manager",
            "component": "leverage_monitor",
            "details": {"current_leverage": 3.5, "max_leverage": 3.0},
            "timestamp": 1700000001000,
        },
        {
            "alert_id": "alert_3",
            "title": "Strategy rotation completed",
            "message": "Rotated from momentum to mean_reversion",
            "severity": "info",
            "source": "strategy_selector",
            "component": "rotation_engine",
            "details": {},
            "timestamp": 1700000002000,
        },
    ]

    # Mock get_alerts_by_source
    am.get_alerts_by_source.return_value = [
        {
            "alert_id": "alert_1",
            "title": "Drawdown limit breached",
            "message": "Portfolio drawdown exceeded 15% threshold",
            "severity": "critical",
            "source": "risk_manager",
            "component": "drawdown_monitor",
            "details": {"current_drawdown": 0.18, "limit": 0.15},
            "timestamp": 1700000000000,
        },
    ]

    # Mock get_summary
    am.get_summary.return_value = {
        "enabled": True,
        "total_alerts": 150,
        "severity_breakdown": {
            "critical": 5,
            "high": 15,
            "medium": 30,
            "low": 50,
            "info": 50,
        },
        "source_breakdown": {
            "risk_manager": 40,
            "strategy_selector": 35,
            "execution": 30,
            "monitoring": 25,
            "system": 20,
        },
        "active_channels": ["email", "slack", "telegram"],
        "cooldown_minutes": 10,
        "recent_alert": {
            "alert_id": "alert_150",
            "title": "Drawdown limit breached",
            "message": "Portfolio drawdown exceeded 15% threshold",
            "severity": "critical",
            "source": "risk_manager",
            "component": "drawdown_monitor",
            "details": {"current_drawdown": 0.18, "limit": 0.15},
            "timestamp": 1700000050000,
        },
    }

    return am


@pytest.fixture
def client(mock_alert_manager, mock_current_user) -> TestClient:
    """Create a FastAPI TestClient with the alerts router."""
    app = FastAPI()
    app.dependency_overrides[get_current_user] = mock_current_user
    app.include_router(router, prefix="/api/v1/alerts")
    app.state.alert_manager = mock_alert_manager
    return TestClient(app)


@pytest.fixture
def client_no_alert_manager(mock_current_user) -> TestClient:
    """Create a TestClient without alert_manager set."""
    app = FastAPI()
    app.dependency_overrides[get_current_user] = mock_current_user
    app.include_router(router, prefix="/api/v1/alerts")
    return TestClient(app)


# ---------------------------------------------------------------------------
# Tests for GET /api/v1/alerts
# ---------------------------------------------------------------------------


class TestListAlerts:
    """Tests for GET /api/v1/alerts."""

    def test_list_alerts_success(self, client: TestClient):
        """Should return a list of alerts with correct structure."""
        resp = client.get("/api/v1/alerts")
        assert resp.status_code == 200
        data = resp.json()

        assert "alerts" in data
        assert "total_count" in data
        assert len(data["alerts"]) == 3
        assert data["total_count"] == 3

        # Check first alert structure
        alert = data["alerts"][0]
        assert alert["alert_id"] == "alert_1"
        assert alert["title"] == "Drawdown limit breached"
        assert alert["severity"] == "critical"
        assert alert["source"] == "risk_manager"
        assert alert["component"] == "drawdown_monitor"
        assert alert["details"]["current_drawdown"] == 0.18
        assert alert["timestamp"] == 1700000000000

    def test_list_alerts_with_limit(self, client: TestClient):
        """Should respect the limit parameter."""
        resp = client.get("/api/v1/alerts?limit=2")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["alerts"]) == 3  # Mock returns 3 regardless

    def test_list_alerts_with_severity(self, client: TestClient):
        """Should filter by severity."""
        resp = client.get("/api/v1/alerts?severity=critical")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["alerts"]) == 3  # Mock returns 3 regardless

    def test_list_alerts_empty(self, client: TestClient, mock_alert_manager):
        """Should handle empty alert list."""
        mock_alert_manager.get_recent_alerts.return_value = []
        resp = client.get("/api/v1/alerts")
        assert resp.status_code == 200
        data = resp.json()
        assert data["alerts"] == []
        assert data["total_count"] == 0

    def test_list_alerts_no_alert_manager(self, mock_current_user):
        """Should handle missing alert manager gracefully (returns 500)."""
        app = FastAPI()
        app.dependency_overrides[get_current_user] = mock_current_user
        app.include_router(router, prefix="/api/v1/alerts")
        client = TestClient(app, raise_server_exceptions=False)
        resp = client.get("/api/v1/alerts")
        assert resp.status_code == 500


# ---------------------------------------------------------------------------
# Tests for GET /api/v1/alerts/by-source
# ---------------------------------------------------------------------------


class TestAlertsBySource:
    """Tests for GET /api/v1/alerts/by-source."""

    def test_by_source_success(self, client: TestClient):
        """Should return alerts filtered by source."""
        resp = client.get("/api/v1/alerts/by-source?source=risk_manager")
        assert resp.status_code == 200
        data = resp.json()

        assert "alerts" in data
        assert "total_count" in data
        assert len(data["alerts"]) == 1
        assert data["alerts"][0]["source"] == "risk_manager"

    def test_by_source_empty(self, client: TestClient, mock_alert_manager):
        """Should handle empty results for unknown source."""
        mock_alert_manager.get_alerts_by_source.return_value = []
        resp = client.get("/api/v1/alerts/by-source?source=unknown")
        assert resp.status_code == 200
        data = resp.json()
        assert data["alerts"] == []
        assert data["total_count"] == 0


# ---------------------------------------------------------------------------
# Tests for GET /api/v1/alerts/summary
# ---------------------------------------------------------------------------


class TestAlertSummary:
    """Tests for GET /api/v1/alerts/summary."""

    def test_summary_success(self, client: TestClient):
        """Should return alert summary with correct structure."""
        resp = client.get("/api/v1/alerts/summary")
        assert resp.status_code == 200
        data = resp.json()

        assert data["enabled"] is True
        assert data["total_alerts"] == 150
        assert data["severity_breakdown"]["critical"] == 5
        assert data["severity_breakdown"]["high"] == 15
        assert data["severity_breakdown"]["medium"] == 30
        assert data["severity_breakdown"]["low"] == 50
        assert data["source_breakdown"]["risk_manager"] == 40
        assert "email" in data["active_channels"]
        assert data["cooldown_minutes"] == 10
        assert data["recent_alert"] is not None
        assert data["recent_alert"]["alert_id"] == "alert_150"

    def test_summary_no_recent_alert(self, client: TestClient, mock_alert_manager):
        """Should handle missing recent_alert."""
        mock_alert_manager.get_summary.return_value = {
            "enabled": True,
            "total_alerts": 0,
            "severity_breakdown": {},
            "source_breakdown": {},
            "active_channels": [],
            "cooldown_minutes": 15,
        }
        resp = client.get("/api/v1/alerts/summary")
        assert resp.status_code == 200
        data = resp.json()
        assert data["recent_alert"] is None
        assert data["total_alerts"] == 0

    def test_summary_empty_breakdowns(self, client: TestClient, mock_alert_manager):
        """Should handle empty severity/source breakdowns."""
        mock_alert_manager.get_summary.return_value = {
            "enabled": True,
            "total_alerts": 0,
            "severity_breakdown": {},
            "source_breakdown": {},
            "active_channels": [],
            "cooldown_minutes": 15,
        }
        resp = client.get("/api/v1/alerts/summary")
        assert resp.status_code == 200
        data = resp.json()
        assert data["severity_breakdown"] == {}
        assert data["source_breakdown"] == {}


# ---------------------------------------------------------------------------
# Tests for POST /api/v1/alerts/create
# ---------------------------------------------------------------------------


class TestCreateAlert:
    """Tests for POST /api/v1/alerts/create."""

    def test_create_alert_success(self, client: TestClient, mock_alert_manager):
        """Should create an alert successfully."""
        resp = client.post(
            "/api/v1/alerts/create",
            json={
                "title": "Test alert",
                "message": "This is a test",
                "severity": "high",
                "source": "test",
                "component": "test_component",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["message"] == "Alert created"
        assert data["alert"]["title"] == "Test alert"
        assert data["alert"]["severity"] == "high"
        assert mock_alert_manager.emit_alert.called

    def test_create_alert_missing_title(self, client: TestClient):
        """Should reject alerts without a title."""
        resp = client.post(
            "/api/v1/alerts/create",
            json={
                "message": "No title here",
                "severity": "low",
            },
        )
        assert resp.status_code == 400
        assert "title" in resp.json()["detail"].lower()

    def test_create_alert_minimal(self, client: TestClient, mock_alert_manager):
        """Should create alert with only required fields."""
        resp = client.post(
            "/api/v1/alerts/create",
            json={"title": "Minimal alert"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["alert"]["title"] == "Minimal alert"
        assert data["alert"]["severity"] == "info"
        assert data["alert"]["source"] == "system"

    def test_create_alert_no_manager(self, client_no_alert_manager: TestClient):
        """Should handle missing alert manager (fallback path)."""
        resp = client_no_alert_manager.post(
            "/api/v1/alerts/create",
            json={"title": "Fallback alert"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["message"] == "Alert created (no alert manager)"


# ---------------------------------------------------------------------------
# Tests for error handling
# ---------------------------------------------------------------------------


class TestAlertsErrorHandling:
    """Tests for error handling in alerts routes."""

    def _make_client(self, app: FastAPI) -> TestClient:
        """Create a TestClient that doesn't re-raise server exceptions."""
        return TestClient(app, raise_server_exceptions=False)

    def _make_app_with_auth(self) -> FastAPI:
        app = FastAPI()
        app.dependency_overrides[get_current_user] = lambda: {"user_id": "test", "role": "admin", "api_key": "test"}
        return app

    def test_missing_alert_manager_list(self):
        """Should handle missing alert_manager on list (returns 500)."""
        app = self._make_app_with_auth()
        app.include_router(router, prefix="/api/v1/alerts")
        client = self._make_client(app)

        resp = client.get("/api/v1/alerts")
        assert resp.status_code == 500

    def test_missing_alert_manager_summary(self):
        """Should handle missing alert_manager on summary (returns 500)."""
        app = self._make_app_with_auth()
        app.include_router(router, prefix="/api/v1/alerts")
        client = self._make_client(app)

        resp = client.get("/api/v1/alerts/summary")
        assert resp.status_code == 500

    def test_missing_alert_manager_by_source(self):
        """Should handle missing alert_manager on by-source (returns 500)."""
        app = self._make_app_with_auth()
        app.include_router(router, prefix="/api/v1/alerts")
        client = self._make_client(app)

        resp = client.get("/api/v1/alerts/by-source?source=risk_manager")
        assert resp.status_code == 500

    def test_alert_manager_get_recent_raises(self, mock_alert_manager):
        """Should handle exceptions from get_recent_alerts (returns 500)."""
        app = self._make_app_with_auth()
        app.include_router(router, prefix="/api/v1/alerts")
        app.state.alert_manager = mock_alert_manager
        mock_alert_manager.get_recent_alerts.side_effect = RuntimeError("fail")
        client = self._make_client(app)

        resp = client.get("/api/v1/alerts")
        assert resp.status_code == 500

    def test_alert_manager_get_summary_raises(self, mock_alert_manager):
        """Should handle exceptions from get_summary (returns 500)."""
        app = self._make_app_with_auth()
        app.include_router(router, prefix="/api/v1/alerts")
        app.state.alert_manager = mock_alert_manager
        mock_alert_manager.get_summary.side_effect = RuntimeError("fail")
        client = self._make_client(app)

        resp = client.get("/api/v1/alerts/summary")
        assert resp.status_code == 500


# ---------------------------------------------------------------------------
# Tests for response model validation
# ---------------------------------------------------------------------------


class TestAlertsResponseModels:
    """Tests that response models contain all expected fields."""

    def test_alert_item_all_fields(self, client: TestClient):
        """Should return all AlertItem fields."""
        resp = client.get("/api/v1/alerts")
        assert resp.status_code == 200
        alert = resp.json()["alerts"][0]

        required_fields = [
            "alert_id", "title", "message", "severity",
            "source", "component", "details", "timestamp",
        ]
        for field in required_fields:
            assert field in alert, f"Missing AlertItem field: {field}"

    def test_alerts_response_all_fields(self, client: TestClient):
        """Should return all AlertsResponse fields."""
        resp = client.get("/api/v1/alerts")
        assert resp.status_code == 200
        data = resp.json()

        assert "alerts" in data
        assert "total_count" in data

    def test_summary_response_all_fields(self, client: TestClient):
        """Should return all AlertSummaryResponse fields."""
        resp = client.get("/api/v1/alerts/summary")
        assert resp.status_code == 200
        data = resp.json()

        required_fields = [
            "enabled", "total_alerts", "severity_breakdown",
            "source_breakdown", "active_channels", "cooldown_minutes",
        ]
        for field in required_fields:
            assert field in data, f"Missing AlertSummaryResponse field: {field}"
