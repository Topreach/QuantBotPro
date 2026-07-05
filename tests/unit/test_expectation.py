"""Tests for the Expectation Drift Model (EDM) components."""

import numpy as np
import pandas as pd
import pytest

from expectation.conditional_model import ConditionalExpectationModel
from expectation.drift_engine import DriftEngine
from expectation.crowding_detector import CrowdingDetector


class TestConditionalExpectationModel:
    """Tests for the Conditional Expectation Model."""

    def setup_method(self):
        self.strategy_name = "test_momentum"
        self.model = ConditionalExpectationModel(
            strategy_name=self.strategy_name,
            config={
                "xgboost": {"n_estimators": 10, "max_depth": 3},
                "lightgbm": {"n_estimators": 10, "num_leaves": 10},
            },
        )

    def test_initialization(self):
        """Model should initialize with correct strategy name."""
        assert self.model.strategy_name == self.strategy_name
        assert self.model._is_fitted is False
        assert self.model._xgb_model is None
        assert self.model._lgb_model is None

    def test_fit_and_predict(self):
        """Model should fit and produce predictions."""
        np.random.seed(42)
        n_samples = 150
        features = pd.DataFrame(
            {
                "feature_1": np.random.randn(n_samples),
                "feature_2": np.random.randn(n_samples),
                "feature_3": np.random.randn(n_samples),
            }
        )
        targets = pd.Series(
            0.01 * features["feature_1"] + 0.02 * features["feature_2"] + np.random.randn(n_samples) * 0.005
        )

        self.model.fit(features, targets)
        assert self.model._is_fitted is True

        test_features = pd.DataFrame(
            {
                "feature_1": np.random.randn(10),
                "feature_2": np.random.randn(10),
                "feature_3": np.random.randn(10),
            }
        )
        predictions = self.model.predict(test_features)
        assert len(predictions) == 10
        assert isinstance(predictions, np.ndarray)

    def test_predict_with_uncertainty(self):
        """Model should provide uncertainty estimates."""
        np.random.seed(42)
        n_samples = 150
        features = pd.DataFrame(
            {
                "feature_1": np.random.randn(n_samples),
                "feature_2": np.random.randn(n_samples),
            }
        )
        targets = pd.Series(0.01 * features["feature_1"] + np.random.randn(n_samples) * 0.005)

        self.model.fit(features, targets)

        test_features = pd.DataFrame(
            {
                "feature_1": np.random.randn(5),
                "feature_2": np.random.randn(5),
            }
        )
        means, uncertainties = self.model.predict_with_uncertainty(test_features)
        assert len(means) == 5
        assert len(uncertainties) == 5
        assert np.all(uncertainties >= 0)

    def test_predict_variance(self):
        """predict_variance should return squared uncertainty."""
        np.random.seed(42)
        n_samples = 150
        features = pd.DataFrame(
            {
                "feature_1": np.random.randn(n_samples),
                "feature_2": np.random.randn(n_samples),
            }
        )
        targets = pd.Series(0.01 * features["feature_1"] + np.random.randn(n_samples) * 0.005)

        self.model.fit(features, targets)

        test_features = pd.DataFrame(
            {
                "feature_1": np.random.randn(5),
                "feature_2": np.random.randn(5),
            }
        )
        variances = self.model.predict_variance(test_features)
        _, uncertainties = self.model.predict_with_uncertainty(test_features)
        assert np.allclose(variances, uncertainties ** 2)

    def test_update_tracks_errors(self):
        """Update should track prediction errors."""
        np.random.seed(42)
        n_samples = 150
        features = pd.DataFrame(
            {
                "feature_1": np.random.randn(n_samples),
                "feature_2": np.random.randn(n_samples),
            }
        )
        targets = pd.Series(0.01 * features["feature_1"] + np.random.randn(n_samples) * 0.005)

        self.model.fit(features, targets)

        # Update with new observation
        new_features = pd.DataFrame(
            {
                "feature_1": [0.5],
                "feature_2": [-0.3],
            }
        )
        self.model.update(new_features, actual_return=0.02)

        assert len(self.model._errors) == 1
        assert len(self.model._predictions) == 1
        assert len(self.model._actuals) == 1

    def test_get_prediction_error_stats(self):
        """Error stats should return valid metrics."""
        stats = self.model.get_prediction_error_stats()
        assert "mae" in stats
        assert "rmse" in stats
        assert "bias" in stats

    def test_not_fitted_returns_zeros(self):
        """Unfitted model should return zeros."""
        features = pd.DataFrame({"f1": [1.0, 2.0]})
        preds = self.model.predict(features)
        assert np.all(preds == 0.0)

        means, uncertainties = self.model.predict_with_uncertainty(features)
        assert np.all(means == 0.0)
        assert np.all(uncertainties == 0.1)


class TestDriftEngine:
    """Tests for the Drift Engine (EDM core)."""

    def setup_method(self):
        self.engine = DriftEngine(
            confidence_level=0.95,
            min_history_days=5,
            decay_factor=0.95,
        )

    def test_initialization(self):
        """Engine should initialize with correct parameters."""
        assert self.engine.confidence_level == 0.95
        assert self.engine.min_history_days == 5
        assert self.engine.decay_factor == 0.95
        assert len(self.engine.expected_returns) == 0

    def test_update_no_drift(self):
        """When expected equals realized, drift should be near zero."""
        strategy = "momentum"
        for _ in range(10):
            self.engine.update_expectations(strategy, 0.01, 0.01)

        drift_info = self.engine.calculate_drift(strategy)
        assert abs(drift_info["drift"]) < 0.001
        assert drift_info["action"] in ("MAINTAIN", "SLIGHT_INCREASE", "SLIGHT_REDUCE")

    def test_update_with_drift(self):
        """When realized consistently exceeds expected, drift should be positive."""
        strategy = "momentum"
        for _ in range(10):
            self.engine.update_expectations(strategy, 0.005, 0.02)

        drift_info = self.engine.calculate_drift(strategy)
        assert drift_info["drift"] > 0
        assert drift_info["z_score"] > 0

    def test_drift_action_increase(self):
        """Strong positive drift should trigger INCREASE action."""
        strategy = "momentum"
        for _ in range(15):
            self.engine.update_expectations(strategy, 0.001, 0.03)

        drift_info = self.engine.calculate_drift(strategy)
        assert drift_info["action"] == "INCREASE"

    def test_drift_action_reduce(self):
        """Strong negative drift should trigger REDUCE action."""
        strategy = "momentum"
        for _ in range(15):
            self.engine.update_expectations(strategy, 0.03, -0.01)

        drift_info = self.engine.calculate_drift(strategy)
        assert drift_info["action"] == "REDUCE"

    def test_insufficient_samples(self):
        """Unknown strategy should return default values."""
        drift_info = self.engine.calculate_drift("unknown_strategy")
        assert drift_info["drift"] == 0.0
        assert drift_info["significant"] is False
        assert drift_info["action"] == "MAINTAIN"

    def test_get_all_drifts(self):
        """get_all_drifts should return drift info for all strategies."""
        self.engine.update_expectations("momentum", 0.01, 0.02)
        self.engine.update_expectations("mean_reversion", 0.01, -0.005)

        all_drifts = self.engine.get_all_drifts()
        assert "momentum" in all_drifts
        assert "mean_reversion" in all_drifts

    def test_get_strategy_rankings(self):
        """Rankings should sort by z-score descending."""
        self.engine.update_expectations("strategy_a", 0.01, 0.03)
        self.engine.update_expectations("strategy_b", 0.01, -0.02)

        rankings = self.engine.get_strategy_rankings()
        assert len(rankings) == 2
        # strategy_a should rank higher (positive drift)
        assert rankings[0][0] == "strategy_a"

    def test_get_summary(self):
        """Summary should contain expected keys."""
        self.engine.update_expectations("momentum", 0.01, 0.02)
        summary = self.engine.get_summary()
        assert "n_strategies" in summary
        assert "total_observations" in summary
        assert "rankings" in summary

    def test_reset(self):
        """Reset should clear all state."""
        self.engine.update_expectations("momentum", 0.01, 0.02)
        self.engine.reset_all()
        assert len(self.engine.expected_returns) == 0
        assert len(self.engine.drifts) == 0


class TestCrowdingDetector:
    """Tests for the Crowding Detector."""

    def setup_method(self):
        self.detector = CrowdingDetector(
            oi_change_threshold=0.30,
            funding_rate_threshold=0.002,
            volume_concentration_threshold=0.40,
        )

    def test_initialization(self):
        """Detector should initialize with correct thresholds."""
        assert self.detector.oi_change_threshold == 0.30
        assert self.detector.funding_rate_threshold == 0.002
        assert self.detector.volume_concentration_threshold == 0.40

    def test_no_crowding(self):
        """Normal market conditions should not trigger crowding."""
        result = self.detector.detect_crowding(
            symbol="BTC/USDT",
            oi_change_pct=0.05,
            funding_rate=0.0001,
            volume_concentration=0.10,
            long_short_ratio=1.2,
        )
        assert result["is_crowded"] is False
        assert result["crowding_score"] < 0.5
        assert result["action"] == "NORMAL"

    def test_high_oi_change(self):
        """High OI change should contribute to crowding."""
        result = self.detector.detect_crowding(
            symbol="BTC/USDT",
            oi_change_pct=0.50,
            funding_rate=0.0001,
            volume_concentration=0.10,
            long_short_ratio=1.2,
        )
        assert result["signals"]["oi_crowding"]["detected"] is True

    def test_extreme_funding(self):
        """Extreme funding rates should contribute to crowding."""
        result = self.detector.detect_crowding(
            symbol="BTC/USDT",
            oi_change_pct=0.05,
            funding_rate=0.005,
            volume_concentration=0.10,
            long_short_ratio=1.2,
        )
        assert result["signals"]["funding_crowding"]["detected"] is True

    def test_high_volume_concentration(self):
        """High volume concentration should contribute to crowding."""
        result = self.detector.detect_crowding(
            symbol="BTC/USDT",
            oi_change_pct=0.05,
            funding_rate=0.0001,
            volume_concentration=0.60,
            long_short_ratio=1.2,
        )
        assert result["signals"]["volume_crowding"]["detected"] is True

    def test_extreme_long_short_ratio(self):
        """Extreme long/short ratio should contribute to crowding."""
        result = self.detector.detect_crowding(
            symbol="BTC/USDT",
            oi_change_pct=0.05,
            funding_rate=0.0001,
            volume_concentration=0.10,
            long_short_ratio=3.0,
        )
        assert result["signals"]["ls_ratio_crowding"]["detected"] is True

    def test_crowding_score_range(self):
        """Crowding score should be between 0 and 1."""
        result = self.detector.detect_crowding(
            symbol="BTC/USDT",
            oi_change_pct=0.50,
            funding_rate=0.005,
            volume_concentration=0.60,
            long_short_ratio=3.0,
        )
        assert 0 <= result["crowding_score"] <= 1.0

    def test_get_crowding_trend(self):
        """Trend should reflect direction of crowding change."""
        self.detector.detect_crowding("BTC/USDT", oi_change_pct=0.1)
        self.detector.detect_crowding("BTC/USDT", oi_change_pct=0.2)
        self.detector.detect_crowding("BTC/USDT", oi_change_pct=0.3)
        trend = self.detector.get_crowding_trend("BTC/USDT", window=3)
        assert trend >= 0  # Crowding increasing

    def test_get_most_crowded(self):
        """Most crowded should return sorted symbols."""
        self.detector.detect_crowding("BTC/USDT", oi_change_pct=0.5, funding_rate=0.005)
        self.detector.detect_crowding("ETH/USDT", oi_change_pct=0.1)
        crowded = self.detector.get_most_crowded(top_n=2)
        assert len(crowded) == 2
        assert crowded[0][0] == "BTC/USDT"  # BTC should be more crowded

    def test_get_position_size_multiplier(self):
        """Position size multiplier should decrease with crowding."""
        # No crowding
        self.detector.detect_crowding("BTC/USDT", oi_change_pct=0.05)
        mult = self.detector.get_position_size_multiplier("BTC/USDT")
        assert mult == 1.0

        # High crowding
        self.detector.detect_crowding("ETH/USDT", oi_change_pct=0.5, funding_rate=0.005,
                                       volume_concentration=0.6, long_short_ratio=3.0)
        mult = self.detector.get_position_size_multiplier("ETH/USDT")
        assert mult < 1.0

    def test_reset(self):
        """Reset should clear all history."""
        self.detector.detect_crowding("BTC/USDT", oi_change_pct=0.5)
        self.detector.reset()
        assert len(self.detector._crowding_history) == 0
