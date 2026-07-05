"""
Tests for Backtest API Routes
=============================
Tests for the /api/v1/backtest endpoints.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.models.backtest import (
    BacktestRunRequest,
    BacktestRunResponse,
    PerformanceMetricsResponse,
    WalkForwardRequest,
    WalkForwardResponse,
    WalkForwardSplit,
)
from api.routes.backtest import router
from api.services.backtest_service import clear_results


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture(autouse=True)
def _clear_results():
    """Clear in-memory backtest results before each test."""
    clear_results()
    yield


@pytest.fixture
def mock_backtest_engine():
    """Create a mock AlphaBacktestEngine."""
    engine = MagicMock()

    # Shared mock metrics (used by both run_backtest and run_walk_forward)
    mock_metrics = MagicMock()
    mock_metrics.total_return = 0.15
    mock_metrics.annualized_return = 0.30
    mock_metrics.annualized_volatility = 0.25
    mock_metrics.sharpe_ratio = 1.2
    mock_metrics.sortino_ratio = 1.8
    mock_metrics.calmar_ratio = 1.5
    mock_metrics.max_drawdown = -0.20
    mock_metrics.max_drawdown_duration = 45
    mock_metrics.win_rate = 0.62
    mock_metrics.profit_factor = 1.8
    mock_metrics.total_trades = 120
    mock_metrics.avg_holding_period = 3.5
    mock_metrics.avg_trade_return = 0.012
    mock_metrics.avg_win = 0.035
    mock_metrics.avg_loss = -0.018
    mock_metrics.best_trade = 0.12
    mock_metrics.worst_trade = -0.08
    mock_metrics.information_coefficient = 0.05
    mock_metrics.ic_std = 0.15
    mock_metrics.ic_ratio = 0.33
    mock_metrics.factor_turnover = 0.25
    mock_metrics.factor_decay_rate = 0.10
    mock_metrics.var_95 = -0.032
    mock_metrics.cvar_95 = -0.045
    mock_metrics.skewness = -0.2
    mock_metrics.kurtosis = 3.1

    async def _run_backtest_side_effect(
        factor_name, factor_values, forward_returns, symbol, regime_labels
    ):
        """Return a mock result that reflects the input parameters."""
        result = MagicMock()
        result.factor_name = factor_name
        result.symbol = symbol
        result.start_date = factor_values.index[0] if hasattr(factor_values, 'index') and len(factor_values.index) > 0 else "2024-01-01"
        result.end_date = factor_values.index[-1] if hasattr(factor_values, 'index') and len(factor_values.index) > 0 else "2024-06-30"
        result.equity_curve = [100.0, 105.0, 102.0, 108.0]
        result.drawdown_curve = [0.0, -2.0, -5.0, -1.0]
        result.monthly_returns = [2.0, -1.0, 3.0, 1.5]
        result.regime_performance = {}
        result.metadata = {"config": {"transaction_cost_pct": 0.001}}
        result.metrics = mock_metrics
        return result

    engine.run_backtest = AsyncMock(side_effect=_run_backtest_side_effect)

    # Mock run_walk_forward result
    async def _run_walk_forward_side_effect(
        factor_name, factor_values, forward_returns, symbol, regime_labels, n_splits=4
    ):
        """Return a mock walk-forward result."""
        return {
            "splits": [
                {
                    "train_start": "2024-01-01",
                    "train_end": "2024-03-15",
                    "test_start": "2024-03-16",
                    "test_end": "2024-04-15",
                    "ic_direction": 0.6,
                    "metrics": mock_metrics,
                },
                {
                    "train_start": "2024-02-01",
                    "train_end": "2024-04-15",
                    "test_start": "2024-04-16",
                    "test_end": "2024-05-15",
                    "ic_direction": 0.7,
                    "metrics": mock_metrics,
                },
            ],
            "average_metrics": mock_metrics,
            "consistency_score": 0.85,
        }

    engine.run_walk_forward = AsyncMock(side_effect=_run_walk_forward_side_effect)

    return engine


@pytest.fixture
def client(mock_backtest_engine) -> TestClient:
    """Create a test client with the backtest router and mocked engine."""
    from fastapi import Depends, Request

    app = FastAPI()
    app.include_router(router, prefix="/api/v1/backtest")

    # Override all PermissionDependency instances to skip auth checks.
    # Since each route uses Depends(PermissionDependency(perm)), we need to
    # override the class itself so all instances are replaced.
    from api.middleware import PermissionDependency

    # The dependency_overrides dict uses the dependency *instance* as key.
    # We need to find all PermissionDependency instances used in the router.
    # Simpler approach: patch the __call__ method on the class.
    # NOTE: The request parameter MUST have a Request type annotation so that
    # FastAPI's dependency injection recognizes it as a Starlette Request
    # rather than treating it as a query parameter.
    original_call = PermissionDependency.__call__

    async def patched_call(self, request: Request):
        request.state.api_key = "test-api-key"
        request.state.user_role = "admin"
        return True

    PermissionDependency.__call__ = patched_call

    # Inject mock backtest engine into app state
    app.state.backtest_engine = mock_backtest_engine

    yield TestClient(app)

    # Restore original
    PermissionDependency.__call__ = original_call


# =============================================================================
# Tests for POST /api/v1/backtest/run
# =============================================================================


class TestBacktestRun:
    """Tests for POST /api/v1/backtest/run."""

    def test_run_success(self, client: TestClient):
        """Should return a BacktestRunResponse with valid metrics."""
        response = client.post(
            "/api/v1/backtest/run",
            json={
                "factor_name": "momentum",
                "symbol": "BTC/USDT",
                "start_date": "2024-01-01",
                "end_date": "2024-06-30",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["factor_name"] == "momentum"
        assert data["symbol"] == "BTC/USDT"
        assert data["result_id"] != ""
        assert data["metrics"]["sharpe_ratio"] == 1.2
        assert data["metrics"]["total_return"] == 0.15
        assert data["metrics"]["total_trades"] == 120
        assert len(data["equity_curve"]) > 0
        assert data["created_at"] != ""

    def test_run_with_config(self, client: TestClient):
        """Should accept optional config overrides."""
        response = client.post(
            "/api/v1/backtest/run",
            json={
                "factor_name": "mean_reversion",
                "symbol": "ETH/USDT",
                "start_date": "2024-01-01",
                "end_date": "2024-06-30",
                "config": {
                    "transaction_cost_pct": 0.002,
                    "min_trades": 50,
                },
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["factor_name"] == "mean_reversion"

    def test_run_missing_required_fields(self, client: TestClient):
        """Should return 422 for missing required fields."""
        response = client.post(
            "/api/v1/backtest/run",
            json={"factor_name": "momentum"},
        )
        assert response.status_code == 422

    def test_run_empty_factor_name(self, client: TestClient):
        """Should return 422 for empty factor name."""
        response = client.post(
            "/api/v1/backtest/run",
            json={
                "factor_name": "",
                "symbol": "BTC/USDT",
                "start_date": "2024-01-01",
                "end_date": "2024-06-30",
            },
        )
        assert response.status_code == 422


# =============================================================================
# Tests for POST /api/v1/backtest/walk-forward
# =============================================================================


class TestWalkForward:
    """Tests for POST /api/v1/backtest/walk-forward."""

    def test_walk_forward_success(self, client: TestClient):
        """Should return a WalkForwardResponse with splits."""
        response = client.post(
            "/api/v1/backtest/walk-forward",
            json={
                "factor_name": "momentum",
                "symbol": "BTC/USDT",
                "start_date": "2024-01-01",
                "end_date": "2024-06-30",
                "n_splits": 4,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["factor_name"] == "momentum"
        assert data["symbol"] == "BTC/USDT"
        assert data["result_id"] != ""
        assert len(data["splits"]) > 0
        assert data["average_metrics"]["sharpe_ratio"] == 1.2
        assert data["consistency_score"] == 0.85
        assert data["created_at"] != ""

    def test_walk_forward_default_splits(self, client: TestClient):
        """Should use default n_splits when not provided."""
        response = client.post(
            "/api/v1/backtest/walk-forward",
            json={
                "factor_name": "momentum",
                "symbol": "BTC/USDT",
                "start_date": "2024-01-01",
                "end_date": "2024-06-30",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["n_splits"] == 4  # default

    def test_walk_forward_invalid_splits(self, client: TestClient):
        """Should return 422 for invalid n_splits."""
        response = client.post(
            "/api/v1/backtest/walk-forward",
            json={
                "factor_name": "momentum",
                "symbol": "BTC/USDT",
                "start_date": "2024-01-01",
                "end_date": "2024-06-30",
                "n_splits": 1,  # below minimum of 2
            },
        )
        assert response.status_code == 422


# =============================================================================
# Tests for GET /api/v1/backtest/results
# =============================================================================


class TestListResults:
    """Tests for GET /api/v1/backtest/results."""

    def test_list_empty(self, client: TestClient):
        """Should return empty list when no results exist."""
        response = client.get("/api/v1/backtest/results")
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 0
        assert data["results"] == []

    def test_list_after_run(self, client: TestClient):
        """Should list results after running a backtest."""
        # Run a backtest first
        client.post(
            "/api/v1/backtest/run",
            json={
                "factor_name": "momentum",
                "symbol": "BTC/USDT",
                "start_date": "2024-01-01",
                "end_date": "2024-06-30",
            },
        )

        # List results
        response = client.get("/api/v1/backtest/results")
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 1
        assert data["results"][0]["factor_name"] == "momentum"
        assert data["results"][0]["sharpe_ratio"] == 1.2

    def test_list_multiple_results(self, client: TestClient):
        """Should list multiple results."""
        client.post(
            "/api/v1/backtest/run",
            json={
                "factor_name": "momentum",
                "symbol": "BTC/USDT",
                "start_date": "2024-01-01",
                "end_date": "2024-06-30",
            },
        )
        client.post(
            "/api/v1/backtest/run",
            json={
                "factor_name": "mean_reversion",
                "symbol": "ETH/USDT",
                "start_date": "2024-01-01",
                "end_date": "2024-06-30",
            },
        )

        response = client.get("/api/v1/backtest/results")
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 2


# =============================================================================
# Tests for GET /api/v1/backtest/results/{result_id}
# =============================================================================


class TestGetResult:
    """Tests for GET /api/v1/backtest/results/{result_id}."""

    def test_get_result_success(self, client: TestClient):
        """Should return a specific backtest result."""
        # Run a backtest first
        run_resp = client.post(
            "/api/v1/backtest/run",
            json={
                "factor_name": "momentum",
                "symbol": "BTC/USDT",
                "start_date": "2024-01-01",
                "end_date": "2024-06-30",
            },
        )
        result_id = run_resp.json()["result_id"]

        # Get the result
        response = client.get(f"/api/v1/backtest/results/{result_id}")
        assert response.status_code == 200
        data = response.json()
        assert data["result_id"] == result_id
        assert data["factor_name"] == "momentum"

    def test_get_result_not_found(self, client: TestClient):
        """Should return 404 for non-existent result."""
        response = client.get("/api/v1/backtest/results/nonexistent-id")
        assert response.status_code == 404

    def test_get_result_walk_forward(self, client: TestClient):
        """Should return a walk-forward result."""
        wf_resp = client.post(
            "/api/v1/backtest/walk-forward",
            json={
                "factor_name": "momentum",
                "symbol": "BTC/USDT",
                "start_date": "2024-01-01",
                "end_date": "2024-06-30",
            },
        )
        result_id = wf_resp.json()["result_id"]

        response = client.get(f"/api/v1/backtest/results/{result_id}")
        assert response.status_code == 200
        data = response.json()
        assert data["result_id"] == result_id
        assert "splits" in data


# =============================================================================
# Tests for DELETE /api/v1/backtest/results/{result_id}
# =============================================================================


class TestDeleteResult:
    """Tests for DELETE /api/v1/backtest/results/{result_id}."""

    def test_delete_result_success(self, client: TestClient):
        """Should delete a backtest result."""
        run_resp = client.post(
            "/api/v1/backtest/run",
            json={
                "factor_name": "momentum",
                "symbol": "BTC/USDT",
                "start_date": "2024-01-01",
                "end_date": "2024-06-30",
            },
        )
        result_id = run_resp.json()["result_id"]

        response = client.delete(f"/api/v1/backtest/results/{result_id}")
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True

        # Verify it's gone
        get_resp = client.get(f"/api/v1/backtest/results/{result_id}")
        assert get_resp.status_code == 404

    def test_delete_result_not_found(self, client: TestClient):
        """Should return 404 for non-existent result."""
        response = client.delete("/api/v1/backtest/results/nonexistent-id")
        assert response.status_code == 404


# =============================================================================
# Tests for Response Model Validation
# =============================================================================


class TestResponseModels:
    """Verify that response models match expected schema."""

    def test_performance_metrics_all_fields(self, client: TestClient):
        """Should include all 25 performance metric fields."""
        response = client.post(
            "/api/v1/backtest/run",
            json={
                "factor_name": "momentum",
                "symbol": "BTC/USDT",
                "start_date": "2024-01-01",
                "end_date": "2024-06-30",
            },
        )
        assert response.status_code == 200
        metrics = response.json()["metrics"]

        expected_fields = [
            "total_return", "annualized_return", "annualized_volatility",
            "sharpe_ratio", "sortino_ratio", "calmar_ratio",
            "max_drawdown", "max_drawdown_duration",
            "win_rate", "profit_factor", "total_trades",
            "avg_holding_period", "avg_trade_return", "avg_win", "avg_loss",
            "best_trade", "worst_trade",
            "information_coefficient", "ic_std", "ic_ratio",
            "factor_turnover", "factor_decay_rate",
            "var_95", "cvar_95", "skewness", "kurtosis",
        ]
        for field in expected_fields:
            assert field in metrics, f"Missing field: {field}"

    def test_backtest_run_response_all_fields(self, client: TestClient):
        """Should include all top-level fields in run response."""
        response = client.post(
            "/api/v1/backtest/run",
            json={
                "factor_name": "momentum",
                "symbol": "BTC/USDT",
                "start_date": "2024-01-01",
                "end_date": "2024-06-30",
            },
        )
        assert response.status_code == 200
        data = response.json()

        expected_fields = [
            "result_id", "factor_name", "symbol",
            "start_date", "end_date", "metrics",
            "equity_curve", "drawdown_curve", "monthly_returns",
            "regime_performance", "metadata", "created_at",
        ]
        for field in expected_fields:
            assert field in data, f"Missing field: {field}"

    def test_walk_forward_response_all_fields(self, client: TestClient):
        """Should include all top-level fields in walk-forward response."""
        response = client.post(
            "/api/v1/backtest/walk-forward",
            json={
                "factor_name": "momentum",
                "symbol": "BTC/USDT",
                "start_date": "2024-01-01",
                "end_date": "2024-06-30",
            },
        )
        assert response.status_code == 200
        data = response.json()

        expected_fields = [
            "result_id", "factor_name", "symbol",
            "start_date", "end_date", "n_splits",
            "splits", "average_metrics", "consistency_score", "created_at",
        ]
        for field in expected_fields:
            assert field in data, f"Missing field: {field}"

    def test_list_response_all_fields(self, client: TestClient):
        """Should include total and results in list response."""
        response = client.get("/api/v1/backtest/results")
        assert response.status_code == 200
        data = response.json()
        assert "total" in data
        assert "results" in data
