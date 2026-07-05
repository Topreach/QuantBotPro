"""
Tests for Predictions Routes
=============================
Tests for GET /api/v1/predictions and GET /api/v1/predictions/accuracy endpoints.

Uses FastAPI TestClient with mocked engine components to avoid real
trading engine dependencies.
"""

from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.routes.predictions import router


# ---------------------------------------------------------------------------
# Mock data
# ---------------------------------------------------------------------------


class MockEnsemblePrediction:
    """Mock ensemble prediction object."""

    def __init__(
        self,
        symbol: str = "BTCUSDT",
        direction: str = "BUY",
        predicted_return: float = 0.05,
        confidence: float = 0.75,
        uncertainty: float = 0.1,
    ):
        self.symbol = symbol
        self.direction = direction
        self.predicted_return = predicted_return
        self.confidence = confidence
        self.uncertainty = uncertainty

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "direction": self.direction,
            "predicted_return": self.predicted_return,
            "confidence": self.confidence,
            "uncertainty": self.uncertainty,
        }


def _make_mock_strategy_selector() -> MagicMock:
    """Create a mock strategy selector with realistic return values."""
    ss = MagicMock()
    ss.get_allocation_summary.return_value = {
        "signals": {
            "momentum": {
                "direction": 1,
                "confidence": 0.8,
                "strength": 0.7,
                "symbol": "BTCUSDT",
            },
            "mean_reversion": {
                "direction": -1,
                "confidence": 0.6,
                "strength": 0.5,
                "symbol": "ETHUSDT",
            },
        },
        "weights": {
            "momentum": 0.6,
            "mean_reversion": 0.4,
        },
    }
    return ss


def _make_mock_drift_engine() -> MagicMock:
    """Create a mock drift engine with realistic return values."""
    de = MagicMock()
    de.get_summary.return_value = {
        "n_strategies": 2,
        "total_observations": 100,
        "strategies_with_significant_drift": 0,
        "rankings": [("momentum", 0.5), ("mean_reversion", 0.3)],
    }
    de.get_all_drifts.return_value = {
        "momentum": {
            "expected": 0.05,
            "drift": 0.02,
            "z_score": 1.5,
            "action": "monitor",
            "n_observations": 50,
        },
        "mean_reversion": {
            "expected": -0.03,
            "drift": -0.01,
            "z_score": 0.8,
            "action": "monitor",
            "n_observations": 50,
        },
    }
    de.get_drift_history.return_value = None
    return de


def _make_mock_position_manager() -> MagicMock:
    """Create a mock position manager."""
    pm = MagicMock()
    pm.get_open_positions.return_value = []
    pm.get_closed_positions.return_value = []
    return pm


def _make_mock_allocator() -> MagicMock:
    """Create a mock allocator."""
    alloc = MagicMock()
    alloc.get_allocation_report.return_value = {
        "capital": 50000.0,
        "exposure": 25000.0,
        "exposure_ratio": 0.5,
    }
    return alloc


def _make_mock_meta_drift_monitor() -> MagicMock:
    """Create a mock meta-drift monitor."""
    mdm = MagicMock()
    mdm.get_confidence.return_value = 0.85
    mdm.should_fallback.return_value = False
    mdm.get_status.return_value = {"status": "normal", "drift_level": "low"}
    return mdm


def _make_mock_rotation_engine() -> MagicMock:
    """Create a mock rotation engine."""
    re = MagicMock()
    re.get_status.return_value = {
        "active_rotation": False,
        "last_rotation": None,
        "rotation_count": 0,
    }
    return re


def _make_mock_ensemble_engine() -> MagicMock:
    """Create a mock ensemble engine."""
    ee = MagicMock()
    ee.get_registered_models.return_value = {}
    ee.get_accuracy.return_value = {
        "overall_accuracy": 0.65,
        "model_details": {},
    }
    ee.get_status.return_value = {"n_models": 0, "ready": False}
    return ee


def _make_mock_probability_calibrator() -> MagicMock:
    """Create a mock probability calibrator."""
    pc = MagicMock()
    pc.get_status.return_value = {
        "n_samples": 50,
        "min_samples": 50,
        "calibration_method": "platt",
        "average_brier_score": 0.12,
        "ece": 0.05,
    }
    return pc


def _make_mock_continuous_learner() -> MagicMock:
    """Create a mock continuous learner."""
    cl = MagicMock()
    cl.get_status.return_value = {
        "total_trades": 50,
        "n_models": 3,
        "drift_alerts": 1,
        "retrain_triggers": 0,
        "leaderboard": [],
        "drift_status": {},
    }
    cl.get_leaderboard.return_value = []
    cl.get_feature_importance.return_value = {"top_features": []}
    return cl


def _make_mock_sentiment_collector() -> MagicMock:
    """Create a mock sentiment collector."""
    sc = MagicMock()
    return sc


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_components() -> Dict[str, Any]:
    """Create mock engine components for predictions."""
    return {
        "strategy_selector": _make_mock_strategy_selector(),
        "drift_engine": _make_mock_drift_engine(),
        "position_manager": _make_mock_position_manager(),
        "allocator": _make_mock_allocator(),
        "meta_drift_monitor": _make_mock_meta_drift_monitor(),
        "rotation_engine": _make_mock_rotation_engine(),
        "ensemble_engine": _make_mock_ensemble_engine(),
        "probability_calibrator": _make_mock_probability_calibrator(),
        "continuous_learner": _make_mock_continuous_learner(),
        "sentiment_collector": _make_mock_sentiment_collector(),
    }


@pytest.fixture
def client(mock_components) -> TestClient:
    """Create a FastAPI TestClient with mocked engine components in app.state."""
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/predictions")

    # Inject mock components into app.state
    for key, value in mock_components.items():
        setattr(app.state, key, value)

    return TestClient(app)


# ---------------------------------------------------------------------------
# Tests for GET /api/v1/predictions
# ---------------------------------------------------------------------------


class TestGetPredictions:
    """Tests for GET /api/v1/predictions."""

    def test_predictions_success(self, client: TestClient):
        """Should return 200 with all prediction sections."""
        response = client.get("/api/v1/predictions")
        assert response.status_code == 200
        data = response.json()

        # Verify top-level structure
        assert "strategies" in data
        assert "signals" in data
        assert "ensemble" in data
        assert "calibration" in data
        assert "continuous_learning" in data
        assert "drift" in data
        assert "meta_drift" in data
        assert "allocation" in data
        assert "rotation" in data
        assert "open_positions" in data
        assert "sentiment" in data
        assert "sentiment_analysis" in data
        assert "n_active_strategies" in data
        assert "n_signals" in data

    def test_predictions_strategies(self, client: TestClient):
        """Should return strategy signals."""
        response = client.get("/api/v1/predictions")
        data = response.json()

        assert len(data["strategies"]) == 2
        strategy_names = {s["name"] for s in data["strategies"]}
        assert "momentum" in strategy_names
        assert "mean_reversion" in strategy_names

    def test_predictions_signals(self, client: TestClient):
        """Should return aggregated signals per symbol."""
        response = client.get("/api/v1/predictions")
        data = response.json()

        assert len(data["signals"]) == 2
        symbols = {s["symbol"] for s in data["signals"]}
        assert "BTCUSDT" in symbols
        assert "ETHUSDT" in symbols

    def test_predictions_drift(self, client: TestClient):
        """Should return drift analysis data."""
        response = client.get("/api/v1/predictions")
        data = response.json()

        drift = data["drift"]
        assert drift["n_strategies"] == 2
        assert drift["total_observations"] == 100
        assert len(drift["rankings"]) == 2
        assert "details" in drift
        assert "momentum" in drift["details"]
        assert "mean_reversion" in drift["details"]

    def test_predictions_meta_drift(self, client: TestClient):
        """Should return meta-drift monitoring status."""
        response = client.get("/api/v1/predictions")
        data = response.json()

        md = data["meta_drift"]
        assert md["confidence"] == 0.85
        assert md["should_fallback"] is False
        assert md["status"]["status"] == "normal"

    def test_predictions_allocation(self, client: TestClient):
        """Should return allocation data."""
        response = client.get("/api/v1/predictions")
        data = response.json()

        alloc = data["allocation"]
        assert alloc["capital"] == 50000.0
        assert alloc["exposure"] == 25000.0
        assert alloc["exposure_ratio"] == 0.5

    def test_predictions_calibration(self, client: TestClient):
        """Should return calibration status."""
        response = client.get("/api/v1/predictions")
        data = response.json()

        cal = data["calibration"]
        assert cal["n_samples"] == 50
        assert cal["calibration_method"] == "platt"
        assert cal["ready"] is True

    def test_predictions_continuous_learning(self, client: TestClient):
        """Should return continuous learning data."""
        response = client.get("/api/v1/predictions")
        data = response.json()

        cl = data["continuous_learning"]
        assert cl["total_trades"] == 50
        assert cl["n_models"] == 3
        assert cl["drift_alerts"] == 1

    def test_predictions_ensemble(self, client: TestClient):
        """Should return ensemble data (status when no prediction exists)."""
        response = client.get("/api/v1/predictions")
        data = response.json()

        ensemble = data["ensemble"]
        assert "status" in ensemble
        assert ensemble["status"]["n_models"] == 0

    def test_predictions_with_ensemble_prediction(self, client: TestClient, mock_components):
        """Should return ensemble prediction when one exists in app state."""
        app = FastAPI()
        app.include_router(router, prefix="/api/v1/predictions")
        for key, value in mock_components.items():
            setattr(app.state, key, value)

        # Set a live ensemble prediction
        pred = MockEnsemblePrediction()
        app.state.latest_ensemble_prediction = pred

        test_client = TestClient(app)
        response = test_client.get("/api/v1/predictions")
        data = response.json()

        ensemble = data["ensemble"]
        assert ensemble["symbol"] == "BTCUSDT"
        assert ensemble["direction"] == "BUY"
        assert ensemble["predicted_return"] == 0.05
        assert ensemble["confidence"] == 0.75

    def test_predictions_empty_strategies(self, client: TestClient, mock_components):
        """Should handle empty strategy selector gracefully."""
        mock_components["strategy_selector"].get_allocation_summary.return_value = {
            "signals": {},
            "weights": {},
        }
        response = client.get("/api/v1/predictions")
        assert response.status_code == 200
        data = response.json()
        assert data["strategies"] == []
        assert data["signals"] == []
        assert data["n_active_strategies"] == 0

    def test_predictions_missing_components(self, client: TestClient, mock_components):
        """Should handle missing components gracefully."""
        app = FastAPI()
        app.include_router(router, prefix="/api/v1/predictions")
        # Only set a subset of components
        app.state.strategy_selector = mock_components["strategy_selector"]

        test_client = TestClient(app)
        response = test_client.get("/api/v1/predictions")
        assert response.status_code == 200
        data = response.json()
        # Should still return basic structure
        assert data["drift"] == {}
        assert data["ensemble"] == {}
        assert data["calibration"] == {}


# ---------------------------------------------------------------------------
# Tests for GET /api/v1/predictions/accuracy
# ---------------------------------------------------------------------------


class TestGetAccuracy:
    """Tests for GET /api/v1/predictions/accuracy."""

    def test_accuracy_success(self, client: TestClient):
        """Should return 200 with accuracy metrics."""
        response = client.get("/api/v1/predictions/accuracy")
        assert response.status_code == 200
        data = response.json()

        assert "models" in data
        assert "feature_importance" in data
        assert "overall" in data
        assert "by_strategy" in data
        assert "total_predictions" in data
        assert "correct_predictions" in data
        assert "meta_confidence" in data
        assert "meta_fallback" in data
        assert "win_rate" in data
        assert "total_trades" in data
        assert "winning_trades" in data

    def test_accuracy_meta_confidence(self, client: TestClient):
        """Should return meta-drift confidence."""
        response = client.get("/api/v1/predictions/accuracy")
        data = response.json()

        assert data["meta_confidence"] == 85.0  # 0.85 * 100
        assert data["meta_fallback"] is False

    def test_accuracy_meta_confidence_none(self, client: TestClient, mock_components):
        """Should handle None meta-drift confidence."""
        mock_components["meta_drift_monitor"].get_confidence.return_value = None
        response = client.get("/api/v1/predictions/accuracy")
        data = response.json()
        assert data["meta_confidence"] is None

    def test_accuracy_zero_trades(self, client: TestClient):
        """Should handle zero trades gracefully."""
        response = client.get("/api/v1/predictions/accuracy")
        data = response.json()

        assert data["total_trades"] == 0
        assert data["win_rate"] == 0.0
        assert data["winning_trades"] == 0

    def test_accuracy_missing_drift_engine(self, client: TestClient, mock_components):
        """Should handle missing drift engine."""
        app = FastAPI()
        app.include_router(router, prefix="/api/v1/predictions")
        # Set all components except drift_engine
        for key, value in mock_components.items():
            if key != "drift_engine":
                setattr(app.state, key, value)

        test_client = TestClient(app)
        response = test_client.get("/api/v1/predictions/accuracy")
        assert response.status_code == 200
        data = response.json()
        assert data["total_predictions"] == 0

    def test_accuracy_missing_meta_drift_monitor(self, client: TestClient, mock_components):
        """Should handle missing meta-drift monitor."""
        app = FastAPI()
        app.include_router(router, prefix="/api/v1/predictions")
        for key, value in mock_components.items():
            if key != "meta_drift_monitor":
                setattr(app.state, key, value)

        test_client = TestClient(app)
        response = test_client.get("/api/v1/predictions/accuracy")
        assert response.status_code == 200
        data = response.json()
        assert data["meta_confidence"] is None
        assert data["meta_fallback"] is False

    def test_accuracy_with_drift_history(self, client: TestClient, mock_components):
        """Should calculate accuracy from drift history."""
        import pandas as pd

        # Create mock drift history with known correct/incorrect predictions
        # Row 0: expected=0.05 (>0), realized=0.03 (>0)  → TP (correct)
        # Row 1: expected=-0.02 (<0), realized=-0.01 (<0) → TN (correct)
        # Row 2: expected=0.04 (>0), realized=-0.02 (<0)  → FP (incorrect)
        # Row 3: expected=-0.01 (<0), realized=0.02 (>0)  → FN (incorrect)
        history_df = pd.DataFrame([
            {"expected": 0.05, "realized": 0.03},   # TP
            {"expected": -0.02, "realized": -0.01},  # TN
            {"expected": 0.04, "realized": -0.02},   # FP
            {"expected": -0.01, "realized": 0.02},   # FN
        ])
        # get_all_drifts() returns 2 strategies (momentum, mean_reversion),
        # so the same 4-row history is counted for each = 8 total
        mock_components["drift_engine"].get_drift_history.return_value = history_df

        response = client.get("/api/v1/predictions/accuracy")
        data = response.json()

        # 2 correct per strategy × 2 strategies = 4 correct out of 8 = 50%
        assert data["total_predictions"] == 8
        assert data["correct_predictions"] == 4
        assert data["overall"] == 50.0

        # Per strategy: TP=1, FP=1, TN=1, FN=1
        # precision = TP/(TP+FP) = 1/2 = 0.5
        # recall = TP/(TP+FN) = 1/2 = 0.5
        # f1_score = 2*0.5*0.5/(0.5+0.5) = 0.5
        for model in data["models"]:
            assert model["precision"] == 0.5
            assert model["recall"] == 0.5
            assert model["f1_score"] == 0.5

    def test_accuracy_empty_drift_history(self, client: TestClient, mock_components):
        """Should handle empty drift history."""
        import pandas as pd

        mock_components["drift_engine"].get_drift_history.return_value = pd.DataFrame()
        response = client.get("/api/v1/predictions/accuracy")
        data = response.json()

        assert data["total_predictions"] == 0
        assert data["correct_predictions"] == 0
        assert data["overall"] == 0.0

    def test_accuracy_drift_history_none(self, client: TestClient, mock_components):
        """Should handle None drift history."""
        mock_components["drift_engine"].get_drift_history.return_value = None
        response = client.get("/api/v1/predictions/accuracy")
        data = response.json()

        assert data["total_predictions"] == 0
        assert data["overall"] == 0.0

    def test_accuracy_with_winning_trades(self, client: TestClient, mock_components):
        """Should calculate win rate from position manager."""
        from unittest.mock import MagicMock

        class MockClosedPosition:
            def to_dict(self):
                return {"pnl": 100.0}

        class MockLosingPosition:
            def to_dict(self):
                return {"pnl": -50.0}

        mock_components["position_manager"].get_closed_positions.return_value = [
            MockClosedPosition(),
            MockClosedPosition(),
            MockLosingPosition(),
        ]

        response = client.get("/api/v1/predictions/accuracy")
        data = response.json()

        assert data["total_trades"] == 3
        assert data["winning_trades"] == 2
        assert data["win_rate"] == 66.7  # 2/3 * 100

    def test_accuracy_safe_float_non_numeric(self, client: TestClient, mock_components):
        """Should handle non-numeric pnl values gracefully."""
        from unittest.mock import MagicMock

        class MockBadPosition:
            def to_dict(self):
                return {"pnl": None}

        mock_components["position_manager"].get_closed_positions.return_value = [
            MockBadPosition(),
        ]

        response = client.get("/api/v1/predictions/accuracy")
        data = response.json()

        assert data["total_trades"] == 1
        assert data["winning_trades"] == 0  # None pnl treated as non-winning
        assert data["win_rate"] == 0.0

    def test_accuracy_safe_round_non_numeric(self, client: TestClient, mock_components):
        """Should handle non-numeric drift values gracefully."""
        mock_components["drift_engine"].get_all_drifts.return_value = {
            "momentum": {
                "expected": None,
                "drift": None,
                "z_score": None,
                "action": "monitor",
                "n_observations": 0,
            },
        }

        response = client.get("/api/v1/predictions/accuracy")
        data = response.json()

        # Should not crash, should return 0 values
        assert data["total_predictions"] == 0
        assert data["overall"] == 0.0

    def test_accuracy_models_structure(self, client: TestClient):
        """Should return models array with correct structure."""
        response = client.get("/api/v1/predictions/accuracy")
        data = response.json()

        assert isinstance(data["models"], list)
        if data["models"]:
            model = data["models"][0]
            assert "name" in model
            assert "accuracy" in model
            assert "drift_score" in model
            assert "drift_severity" in model
            assert "status" in model
            assert "retrain_needed" in model
