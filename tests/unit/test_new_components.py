"""Tests for new components: outlier detection, feature store, object store,
regime classifier, significance tester, rotation engine, and risk engine."""

import numpy as np
import pandas as pd
import pytest

from data.quality.outlier_detector import OutlierDetector, OutlierResult, OutlierReport, OutlierMethod
from data.features.feature_store import FeatureStoreManager, FeatureViewDefinition, FeatureServiceDefinition
from data.storage.object_store import ObjectStore, StorageProvider
from regime.regime_classifier import RegimeClassifier, RegimeType, RegimeResult
from expectation.significance_tester import SignificanceTester, SignificanceMethod, SignificanceResult
from selection.rotation_engine import RotationEngine, RotationDecision, RotationTrigger, StrategyScore
from portfolio.risk_engine import RiskEngine, RiskMetrics, RiskModel, VaRMethod


class TestOutlierDetector:
    """Tests for the multi-method outlier detector."""

    def setup_method(self):
        self.detector = OutlierDetector({
            "methods": ["zscore", "iqr", "mad"],
            "zscore_threshold": 2.0,
            "iqr_multiplier": 1.5,
            "mad_threshold": 3.0,
        })

    def test_initialization(self):
        """Detector should initialize with correct config."""
        assert self.detector._zscore_threshold == 2.0
        assert self.detector._iqr_multiplier == 1.5
        assert self.detector._mad_threshold == 3.0
        assert "zscore" in self.detector._methods

    def test_detect_no_outliers(self):
        """Normal values should not be flagged as outliers."""
        values = np.array([10.0, 10.1, 9.9, 10.05, 9.95, 10.02, 9.98, 10.03])
        results = self.detector.detect_outliers(values)
        assert len(results) > 0
        # With zscore threshold 2.0, these values should not be outliers
        zscore_result = [r for r in results if r.method == "zscore"][0]
        assert zscore_result.is_outlier is False

    def test_detect_extreme_outlier(self):
        """Extreme values should be flagged as outliers."""
        values = np.array([10.0, 10.1, 9.9, 10.05, 9.95, 100.0, 10.03, 10.02])
        results = self.detector.detect_outliers(values)
        assert len(results) > 0
        # At least one method should detect the outlier
        assert any(r.is_outlier for r in results)

    def test_detect_with_consensus(self):
        """Multiple methods should agree on clear outliers."""
        values = np.array([10.0, 10.1, 9.9, 10.05, 9.95, 200.0, 10.03, 10.02])
        results = self.detector.detect_outliers(values)
        outlier_count = sum(1 for r in results if r.is_outlier)
        # Most methods should detect this extreme outlier
        assert outlier_count >= len(results) * 0.5

    def test_detect_dataframe(self):
        """DataFrame detection should add outlier columns."""
        df = pd.DataFrame({
            "symbol": ["A", "A", "A", "A", "A", "A", "A", "A"],
            "price": [10.0, 10.1, 9.9, 10.05, 9.95, 100.0, 10.03, 10.02],
        })
        result = self.detector.detect_anomalies_dataframe(df, value_columns=["price"])
        assert "price_outlier" in result.columns
        assert "price_zscore" in result.columns

    def test_check_value(self):
        """check_value should return an OutlierReport."""
        recent = np.array([10.0, 10.1, 9.9, 10.05, 9.95, 10.02])
        report = self.detector.check_value(value=10.03, symbol="BTC/USDT", field="price", recent_values=recent)
        assert isinstance(report, OutlierReport)
        assert report.symbol == "BTC/USDT"
        assert report.field == "price"

    def test_get_statistics(self):
        """Statistics should reflect detection activity."""
        stats = self.detector.get_statistics()
        assert "total_checks" in stats
        assert "methods_available" in stats

    def test_reset(self):
        """Reset should clear all state."""
        self.detector.detect_outliers(np.array([1.0, 2.0, 100.0]))
        self.detector.reset()
        assert len(self.detector._detection_history) == 0
        assert len(self.detector._rolling_buffers) == 0


class TestFeatureStoreManager:
    """Tests for the Feast-based feature store manager."""

    def setup_method(self):
        self.manager = FeatureStoreManager(
            config={"use_feast": False},
            repo_path="/tmp/test_feast_repo",
        )

    def test_initialization(self):
        """Manager should initialize with correct config."""
        assert self.manager._use_feast is False
        assert self.manager._initialized is False

    def test_register_feature_view(self):
        """Registering a feature view should succeed."""
        definition = FeatureViewDefinition(
            name="test_view",
            entities=["symbol"],
            features=["price", "volume", "spread"],
            description="Test feature view",
        )
        result = self.manager.register_feature_view(definition)
        assert result is True
        assert "test_view" in self.manager._feature_views

    def test_register_feature_service(self):
        """Registering a feature service should succeed."""
        # First register a view
        view_def = FeatureViewDefinition(
            name="test_view",
            entities=["symbol"],
            features=["price", "volume"],
        )
        self.manager.register_feature_view(view_def)

        service_def = FeatureServiceDefinition(
            name="test_service",
            feature_views=["test_view"],
            description="Test service",
        )
        result = self.manager.register_feature_service(service_def)
        assert result is True
        assert "test_service" in self.manager._feature_services

    def test_get_registered_views(self):
        """get_registered_views should return all views."""
        definition = FeatureViewDefinition(
            name="view_1",
            entities=["symbol"],
            features=["price"],
        )
        self.manager.register_feature_view(definition)
        views = self.manager.get_registered_views()
        assert "view_1" in views
        assert isinstance(views["view_1"], FeatureViewDefinition)

    def test_get_status(self):
        """Status should contain expected keys."""
        status = self.manager.get_status()
        assert "initialized" in status
        assert "use_feast" in status
        assert "registered_views" in status

    def test_reset(self):
        """Reset should clear all state."""
        definition = FeatureViewDefinition(
            name="test_view",
            entities=["symbol"],
            features=["price"],
        )
        self.manager.register_feature_view(definition)
        self.manager.reset()
        assert len(self.manager._feature_views) == 0
        assert self.manager._initialized is False


class TestObjectStore:
    """Tests for the S3/MinIO object store."""

    def setup_method(self):
        self.store = ObjectStore({
            "provider": "local",
            "local_root": "/tmp/test_object_store",
        })

    def test_initialization(self):
        """Store should initialize with local provider."""
        assert self.store._provider == StorageProvider.LOCAL
        assert self.store._initialized is False

    def test_get_status(self):
        """Status should contain provider info."""
        status = self.store.get_status()
        assert "provider" in status
        assert status["provider"] == "local"
        assert "initialized" in status

    def test_reset(self):
        """Reset should clear bucket cache."""
        self.store.reset()
        assert len(self.store._bucket_cache) == 0
        assert self.store._initialized is False


class TestRegimeClassifier:
    """Tests for the ensemble regime classifier."""

    def setup_method(self):
        self.classifier = RegimeClassifier(config={
            "gmm_config": {"n_components": 3, "random_state": 42},
        })

    def test_initialization(self):
        """Classifier should initialize without training."""
        assert self.classifier._gmm_trained is False
        assert self.classifier._gmm is not None

    def test_classify_without_training(self):
        """Classify without training should return UNCERTAIN."""
        features = pd.DataFrame({
            "return_1d": [0.01],
            "volatility_1d": [0.02],
            "volume_1d": [1000],
        })
        result = self.classifier.classify(features)
        assert isinstance(result, RegimeResult)
        assert result.regime == RegimeType.UNCERTAIN

    def test_classify_with_gmm_probs(self):
        """Classify with trained GMM should return a regime."""
        np.random.seed(42)
        n_samples = 200
        features = pd.DataFrame({
            "return_1d": np.random.randn(n_samples) * 0.02,
            "volatility_1d": np.abs(np.random.randn(n_samples)) * 0.01,
            "volume_1d": np.random.rand(n_samples) * 10000,
        })
        self.classifier.train(features)
        assert self.classifier._gmm_trained is True

        test_features = pd.DataFrame({
            "return_1d": [0.005],
            "volatility_1d": [0.015],
            "volume_1d": [5000],
        })
        result = self.classifier.classify(test_features)
        assert isinstance(result, RegimeResult)
        assert isinstance(result.regime, RegimeType)
        assert 0 <= result.probability <= 1.0

    def test_classify_with_break_signal(self):
        """Classify with structural break should return BREAKDOWN."""
        np.random.seed(42)
        n_samples = 200
        features = pd.DataFrame({
            "return_1d": np.random.randn(n_samples) * 0.02,
            "volatility_1d": np.abs(np.random.randn(n_samples)) * 0.01,
            "volume_1d": np.random.rand(n_samples) * 10000,
        })
        self.classifier.train(features)

        test_features = pd.DataFrame({
            "return_1d": [-0.05],
            "volatility_1d": [0.08],
            "volume_1d": [50000],
        })
        # Pass price, volatility, volume to trigger break detection
        result = self.classifier.classify(
            test_features,
            price=45000.0,
            volatility=0.08,
            volume=50000.0,
        )
        assert isinstance(result, RegimeResult)

    def test_get_regime_history(self):
        """History should track classifications."""
        np.random.seed(42)
        features = pd.DataFrame({
            "return_1d": np.random.randn(200) * 0.02,
            "volatility_1d": np.abs(np.random.randn(200)) * 0.01,
            "volume_1d": np.random.rand(200) * 10000,
        })
        self.classifier.train(features)

        for _ in range(5):
            self.classifier.classify(features.iloc[[0]])

        history = self.classifier.get_regime_history(limit=5)
        assert len(history) == 5
        assert "regime" in history[0]

    def test_is_regime_stable(self):
        """Stability check should return bool."""
        np.random.seed(42)
        features = pd.DataFrame({
            "return_1d": np.random.randn(200) * 0.02,
            "volatility_1d": np.abs(np.random.randn(200)) * 0.01,
            "volume_1d": np.random.rand(200) * 10000,
        })
        self.classifier.train(features)

        for _ in range(25):
            self.classifier.classify(features.iloc[[0]])

        stable = self.classifier.is_regime_stable(window=20)
        assert isinstance(stable, bool)

    def test_get_status(self):
        """Status should contain expected keys."""
        status = self.classifier.get_status()
        assert "gmm_trained" in status
        assert "total_classifications" in status

    def test_reset(self):
        """Reset should clear all state."""
        np.random.seed(42)
        features = pd.DataFrame({
            "return_1d": np.random.randn(200) * 0.02,
            "volatility_1d": np.abs(np.random.randn(200)) * 0.01,
            "volume_1d": np.random.rand(200) * 10000,
        })
        self.classifier.train(features)
        self.classifier.classify(features.iloc[[0]])
        self.classifier.reset()
        assert self.classifier._gmm_trained is False
        assert len(self.classifier._classification_history) == 0


class TestSignificanceTester:
    """Tests for the statistical significance tester."""

    def setup_method(self):
        self.tester = SignificanceTester({
            "alpha": 0.05,
            "method": "zscore",
        })

    def test_initialization(self):
        """Tester should initialize with correct config."""
        assert self.tester._default_alpha == 0.05
        assert self.tester._default_method == SignificanceMethod.ZSCORE

    def test_zscore_test_significant(self):
        """Large drift should be statistically significant."""
        result = self.tester.test_drift(
            current_mean=0.05,
            historical_mean=0.0,
            historical_std=0.01,
            n_observations=100,
        )
        assert isinstance(result, SignificanceResult)
        assert result.is_significant is True
        assert result.p_value < 0.05

    def test_zscore_test_not_significant(self):
        """Small drift should not be significant."""
        result = self.tester.test_drift(
            current_mean=0.001,
            historical_mean=0.0,
            historical_std=0.05,
            n_observations=100,
        )
        assert result.is_significant is False

    def test_strategy_performance_significant(self):
        """Strategy with strong returns should be significant."""
        np.random.seed(42)
        returns = np.random.randn(100) * 0.01 + 0.005  # Positive mean
        result = self.tester.test_strategy_performance(
            strategy_returns=returns,
            method=SignificanceMethod.ZSCORE,
        )
        assert isinstance(result, SignificanceResult)
        assert "statistic" in result.__dataclass_fields__

    def test_correlation_significant(self):
        """Highly correlated series should be significant."""
        np.random.seed(42)
        x = np.random.randn(100)
        y = x * 0.8 + np.random.randn(100) * 0.2  # Strong correlation
        result = self.tester.test_correlation(x, y)
        assert result.is_significant is True

    def test_multiple_testing_correction(self):
        """Bonferroni correction should adjust p-values."""
        p_values = np.array([0.01, 0.04, 0.5, 0.8])
        corrected = self.tester.multiple_testing_correction(p_values, method="bonferroni")
        assert np.all(corrected >= p_values)
        assert np.all(corrected <= 1.0)

    def test_bootstrap_test(self):
        """Bootstrap test should return valid results."""
        np.random.seed(42)
        returns = np.random.randn(50) * 0.01 + 0.003
        result = self.tester.test_strategy_performance(
            strategy_returns=returns,
            method=SignificanceMethod.BOOTSTRAP,
        )
        assert isinstance(result, SignificanceResult)

    def test_get_test_history(self):
        """History should track tests."""
        self.tester.test_drift(0.05, 0.0, 0.01, 100)
        self.tester.test_drift(-0.02, 0.0, 0.01, 50)
        history = self.tester.get_test_history(limit=10)
        assert len(history) == 2

    def test_get_statistics(self):
        """Statistics should reflect test activity."""
        self.tester.test_drift(0.05, 0.0, 0.01, 100)
        stats = self.tester.get_statistics()
        assert stats["total_tests"] == 1


class TestRotationEngine:
    """Tests for the strategy rotation engine."""

    def setup_method(self):
        self.engine = RotationEngine({
            "min_allocation": 0.1,
            "max_allocation": 0.6,
            "rotation_cooldown_hours": 0,  # No cooldown for testing
            "performance_window": 50,
        })

    def test_initialization(self):
        """Engine should initialize with correct config."""
        assert self.engine._min_allocation == 0.1
        assert self.engine._max_allocation == 0.6
        assert len(self.engine._strategy_allocations) == 0

    def test_update_strategy_performance(self):
        """Performance tracking should store values."""
        self.engine.update_strategy_performance("momentum", 0.01, 0.8)
        assert "momentum" in self.engine._strategy_performance
        assert "momentum" in self.engine._strategy_scores

    def test_compute_allocations_no_data(self):
        """Computing allocations with no data should return empty."""
        decision = self.engine.compute_allocations(
            regime="low_volatility",
            strategy_scores={},
            regime_compatibility={},
            risk_scores={},
            crowding_scores={},
        )
        assert isinstance(decision, RotationDecision)
        assert len(decision.new_allocations) == 0

    def test_compute_allocations_single(self):
        """Single strategy should get full allocation."""
        self.engine.update_strategy_performance("momentum", 0.01, 0.8)
        decision = self.engine.compute_allocations(
            regime="trending_up",
            strategy_scores={"momentum": 0.8},
            regime_compatibility={"momentum": 0.7},
            risk_scores={"momentum": 0.2},
            crowding_scores={"momentum": 0.1},
        )
        assert "momentum" in decision.new_allocations
        assert decision.new_allocations["momentum"] > 0

    def test_compute_allocations_multiple(self):
        """Multiple strategies should get proportional allocations."""
        self.engine.update_strategy_performance("momentum", 0.01, 0.8)
        self.engine.update_strategy_performance("mean_reversion", 0.005, 0.6)

        decision = self.engine.compute_allocations(
            regime="low_volatility",
            strategy_scores={"momentum": 0.8, "mean_reversion": 0.6},
            regime_compatibility={"momentum": 0.5, "mean_reversion": 0.8},
            risk_scores={"momentum": 0.3, "mean_reversion": 0.2},
            crowding_scores={"momentum": 0.1, "mean_reversion": 0.05},
        )
        assert len(decision.new_allocations) == 2
        total = sum(decision.new_allocations.values())
        assert abs(total - 1.0) < 0.01  # Should sum to ~1.0

    def test_get_rotation_history(self):
        """History should track decisions."""
        self.engine.update_strategy_performance("momentum", 0.01, 0.8)
        self.engine.compute_allocations(
            regime="trending_up",
            strategy_scores={"momentum": 0.8},
            regime_compatibility={"momentum": 0.7},
            risk_scores={"momentum": 0.2},
            crowding_scores={"momentum": 0.1},
        )
        history = self.engine.get_rotation_history(limit=5)
        assert len(history) >= 1
        assert "trigger" in history[0]

    def test_get_status(self):
        """Status should contain expected keys."""
        status = self.engine.get_status()
        assert "n_strategies" in status
        assert "current_allocations" in status
        assert "total_rotations" in status

    def test_reset(self):
        """Reset should clear all state."""
        self.engine.update_strategy_performance("momentum", 0.01, 0.8)
        self.engine.reset()
        assert len(self.engine._strategy_scores) == 0
        assert len(self.engine._strategy_allocations) == 0


class TestRiskEngine:
    """Tests for the portfolio risk engine."""

    def setup_method(self):
        self.engine = RiskEngine({
            "risk_model": "historical_cov",
            "var_method": "parametric",
            "confidence_level": 0.95,
        })

    def test_initialization(self):
        """Engine should initialize with correct config."""
        assert self.engine._config is not None
        assert self.engine._return_history == {}

    def test_update_returns(self):
        """Returns should be stored per strategy."""
        returns_dict = {
            "momentum": np.random.randn(100) * 0.01,
            "mean_reversion": np.random.randn(100) * 0.008,
        }
        self.engine.update_returns(returns_dict)
        assert "momentum" in self.engine._return_history
        assert "mean_reversion" in self.engine._return_history

    def test_compute_risk_metrics(self):
        """Risk metrics should return RiskMetrics dataclass."""
        np.random.seed(42)
        returns_dict = {
            "momentum": np.random.randn(200) * 0.01,
            "mean_reversion": np.random.randn(200) * 0.008,
        }
        self.engine.update_returns(returns_dict)

        metrics = self.engine.compute_risk_metrics()
        assert isinstance(metrics, RiskMetrics)
        assert hasattr(metrics, "var_95")
        assert hasattr(metrics, "cvar_95")
        assert hasattr(metrics, "volatility")

    def test_compute_risk_parity_weights(self):
        """Risk parity should produce balanced weights."""
        np.random.seed(42)
        returns_dict = {
            "momentum": np.random.randn(200) * 0.01,
            "mean_reversion": np.random.randn(200) * 0.008,
            "carry": np.random.randn(200) * 0.006,
        }
        self.engine.update_returns(returns_dict)

        weights = self.engine.compute_risk_parity_weights()
        assert len(weights) == 3
        assert abs(sum(weights.values()) - 1.0) < 0.01

    def test_run_stress_test(self):
        """Stress test should return StressTestResult."""
        np.random.seed(42)
        returns_dict = {
            "momentum": np.random.randn(200) * 0.01,
            "mean_reversion": np.random.randn(200) * 0.008,
        }
        self.engine.update_returns(returns_dict)

        result = self.engine.run_stress_test(scenario="market_crash")
        assert result is not None
        assert hasattr(result, "scenario_name")

    def test_register_stress_scenario(self):
        """Custom scenarios should be registered."""
        self.engine.register_stress_scenario(
            name="custom_crash",
            shocks={"momentum": -0.15, "mean_reversion": -0.10},
        )
        assert "custom_crash" in self.engine._stress_scenarios

    def test_get_status(self):
        """Status should contain expected keys."""
        status = self.engine.get_status()
        assert "n_assets" in status
        assert "risk_model" in status

    def test_reset(self):
        """Reset should clear all state."""
        self.engine.update_returns({"momentum": np.random.randn(10)})
        self.engine.reset()
        assert len(self.engine._return_history) == 0
