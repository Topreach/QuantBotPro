"""
Tests for new layers: Alternative Data, Alpha Research, Portfolio Optimization, Market Microstructure.
"""

import asyncio
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytest

from src.alternative_data.onchain_metrics import (
    ChainType,
    OnChainMetricType,
    OnChainMetricsCollector,
    WhaleTransaction,
)
from src.alternative_data.social_sentiment import (
    SentimentSource,
    SentimentLabel,
    SocialSentimentCollector,
    SentimentSignal,
)
from src.alternative_data.macro_data import (
    MacroIndicatorType,
    MacroRegime,
    MacroDataCollector,
)
from src.alpha_research.alpha_factory import (
    FactorType,
    FactorTransform,
    AlphaFactor,
    AlphaSignal,
    AlphaFactory,
)
from src.alpha_research.factor_library import (
    FactorUniverse,
    FactorDefinition,
    FactorLibrary,
)
from src.alpha_research.backtest_engine import (
    PerformanceMetrics,
    BacktestResult,
    AlphaBacktestEngine,
)
from src.portfolio.optimization.black_litterman import (
    InvestorView,
    BlackLittermanResult,
    BlackLittermanOptimizer,
)
from src.portfolio.optimization.hrp import HRPResult, HRPOptimizer
from src.portfolio.optimization.kelly_sizing import KellyResult, KellySizing
from src.portfolio.optimization.mpt_optimizer import MPTOptimizationResult, MPTOptimizer
from src.microstructure.order_flow import (
    TradeDirection,
    OrderFlowImbalance,
    OrderFlowAnalyzer,
)
from src.microstructure.spoofing_detector import (
    ManipulationType,
    SpoofingAlert,
    OrderBookSnapshot,
    SpoofingDetector,
)
from src.microstructure.liquidity_analyzer import (
    LiquidityTier,
    MarketDepth,
    LiquidityScore,
    LiquidityAnalyzer,
)


# =============================================================================
# Alternative Data Layer Tests
# =============================================================================


class TestOnChainMetricsCollector:
    """Tests for the OnChainMetricsCollector."""

    def setup_method(self):
        self.collector = OnChainMetricsCollector()

    def test_initialization(self):
        """Test default initialization."""
        assert self.collector is not None
        assert self.collector._whale_thresholds is not None
        # Keys are chain.value ("bitcoin", "ethereum", etc.)
        assert "bitcoin" in self.collector._whale_thresholds
        assert "ethereum" in self.collector._whale_thresholds

    def test_collect_all_returns_dict(self):
        """Test collect_all returns a dict (async)."""
        result = asyncio.run(self.collector.collect_all())
        assert isinstance(result, dict)
        # Should have chain entries
        assert len(result) > 0

    def test_chain_metrics_have_required_fields(self):
        """Test collected chain metrics have required fields."""
        result = asyncio.run(self.collector.collect_all())
        for chain_name, metrics in result.items():
            assert isinstance(metrics, dict)
            assert "active_addresses" in metrics
            assert "tx_count" in metrics
            assert "whale_txns" in metrics

    def test_whale_detection_returns_list(self):
        """Test get_whale_alerts returns a list."""
        alerts = self.collector.get_whale_alerts(min_amount_usd=1_000_000, lookback_hours=1)
        assert isinstance(alerts, list)
        if alerts:
            assert isinstance(alerts[0], WhaleTransaction)

    def test_exchange_flow_signal(self):
        """Test get_exchange_flow_signal returns correct structure."""
        signal = self.collector.get_exchange_flow_signal(chain=None, lookback_days=7)
        assert isinstance(signal, dict)
        assert "signal" in signal
        assert "strength" in signal
        assert "direction" in signal
        # When no data, these keys may not be present
        if signal.get("direction") != "neutral":
            assert "avg_net_flow_usd" in signal
            assert "sample_size" in signal

    def test_stablecoin_ratio(self):
        """Test get_stablecoin_ratio returns float or None."""
        ratio = self.collector.get_stablecoin_ratio()
        assert ratio is None or isinstance(ratio, float)

    def test_network_health_score(self):
        """Test get_network_health_score returns a float."""
        score = self.collector.get_network_health_score(ChainType.BITCOIN)
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0

    def test_get_status(self):
        """Test get_status returns correct structure."""
        status = self.collector.get_status()
        assert isinstance(status, dict)
        assert "total_metrics_collected" in status

    def test_reset(self):
        """Test reset clears state."""
        asyncio.run(self.collector.collect_all())
        self.collector.reset()
        status = self.collector.get_status()
        assert status["total_metrics_collected"] == 0


class TestSocialSentimentCollector:
    """Tests for the SocialSentimentCollector."""

    def setup_method(self):
        self.collector = SocialSentimentCollector()

    def test_initialization(self):
        """Test default initialization."""
        assert self.collector is not None
        # Uses _enabled_sources, not _sources
        assert hasattr(self.collector, "_enabled_sources")
        assert len(self.collector._enabled_sources) > 0

    def test_collect_all_returns_dict(self):
        """Test collect_all returns a dict (async)."""
        result = asyncio.run(self.collector.collect_all())
        assert isinstance(result, dict)

    def test_aggregate_sentiment(self):
        """Test get_aggregate_sentiment requires symbol."""
        signal = self.collector.get_aggregate_sentiment(symbol="BTC", lookback_hours=24)
        assert signal is None or isinstance(signal, SentimentSignal)

    def test_sentiment_divergence(self):
        """Test get_sentiment_divergence requires symbol."""
        divergence = self.collector.get_sentiment_divergence(
            symbol="BTC", price_change_pct=2.5, lookback_hours=24
        )
        assert isinstance(divergence, dict)
        assert "divergence" in divergence
        assert "type" in divergence

    def test_trending_symbols(self):
        """Test get_trending_symbols returns list."""
        trending = self.collector.get_trending_symbols(top_n=5)
        assert isinstance(trending, list)

    def test_social_impact_score(self):
        """Test get_social_impact_score requires symbol."""
        score = self.collector.get_social_impact_score(symbol="BTC")
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0

    def test_get_status(self):
        """Test get_status returns correct structure."""
        status = self.collector.get_status()
        assert isinstance(status, dict)
        assert "total_signals_collected" in status

    def test_reset(self):
        """Test reset clears state."""
        asyncio.run(self.collector.collect_all())
        self.collector.reset()
        status = self.collector.get_status()
        assert status["total_signals_collected"] == 0


class TestMacroDataCollector:
    """Tests for the MacroDataCollector."""

    def setup_method(self):
        self.collector = MacroDataCollector()

    def test_initialization(self):
        """Test default initialization."""
        assert self.collector is not None
        assert hasattr(self.collector, "_indicators")

    def test_collect_all_returns_dict(self):
        """Test collect_all returns a dict (async)."""
        result = asyncio.run(self.collector.collect_all())
        assert isinstance(result, dict)
        assert "US" in result or "global" in result

    def test_macro_regime_estimation(self):
        """Test get_macro_regime returns correct structure."""
        regime = self.collector.get_macro_regime()
        assert isinstance(regime, dict)
        assert "regime" in regime
        assert "confidence" in regime

    def test_risk_appetite(self):
        """Test get_risk_appetite returns correct structure."""
        appetite = self.collector.get_risk_appetite()
        assert isinstance(appetite, dict)
        assert "score" in appetite
        assert "label" in appetite

    def test_economic_surprise_index(self):
        """Test get_economic_surprise_index returns float."""
        index = self.collector.get_economic_surprise_index()
        assert isinstance(index, float)

    def test_correlation_with_macro(self):
        """Test get_correlation_with_macro requires indicator_name."""
        asset_returns = np.random.randn(252)
        corr = self.collector.get_correlation_with_macro(
            asset_returns=asset_returns,
            indicator_name="fed_funds_rate",
            lookback=252,
        )
        assert isinstance(corr, float)

    def test_get_status(self):
        """Test get_status returns correct structure."""
        status = self.collector.get_status()
        assert isinstance(status, dict)
        # Key is "total_indicators" (not "total_indicators_collected")
        assert "total_indicators" in status

    def test_reset(self):
        """Test reset clears state."""
        asyncio.run(self.collector.collect_all())
        self.collector.reset()
        status = self.collector.get_status()
        assert status["total_indicators"] == 0


# =============================================================================
# Alpha Research Framework Tests
# =============================================================================


class TestAlphaFactory:
    """Tests for the AlphaFactory."""

    def setup_method(self):
        self.factory = AlphaFactory()

    def test_initialization(self):
        """Test default initialization."""
        assert self.factory is not None
        status = self.factory.get_status()
        assert status["total_factors"] > 0
        assert status["active_factors"] > 0

    def test_generate_signals(self):
        """Test generate_signals with sufficient data."""
        n = 200
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        market_data = pd.DataFrame(
            {"close": 100 + np.cumsum(np.random.randn(n) * 0.5)},
            index=dates,
        )
        features = pd.DataFrame(
            {
                "returns": np.random.randn(n) * 0.02,
                "volume": np.random.randn(n) * 100 + 1000,
                "volatility": np.abs(np.random.randn(n)) * 0.01,
            },
            index=dates,
        )
        signals = self.factory.generate_signals(
            market_data=market_data, features=features
        )
        assert isinstance(signals, list)
        if signals:
            assert isinstance(signals[0], AlphaSignal)

    def test_generate_signals_insufficient_data(self):
        """Test generate_signals with insufficient data returns empty list."""
        market_data = pd.DataFrame({"close": [100, 101]})
        features = pd.DataFrame({"returns": [0.01, -0.005]})
        signals = self.factory.generate_signals(
            market_data=market_data, features=features
        )
        assert isinstance(signals, list)

    def test_register_custom_factor(self):
        """Test registering a custom factor."""
        factor = AlphaFactor(
            name="test_momentum_5",
            factor_type=FactorType.MOMENTUM,
            description="5-day momentum test",
            transform=FactorTransform.ZSCORE,
            params={"period": 5},
        )
        result = self.factory.register_factor(factor)
        assert result is True
        assert "test_momentum_5" in self.factory._factors

    def test_update_factor_ic(self):
        """Test update_factor_ic with realized returns."""
        # First generate some signals to have factor values
        n = 200
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        market_data = pd.DataFrame(
            {"close": 100 + np.cumsum(np.random.randn(n) * 0.5)},
            index=dates,
        )
        features = pd.DataFrame(
            {
                "returns": np.random.randn(n) * 0.02,
                "volume": np.random.randn(n) * 100 + 1000,
                "volatility": np.abs(np.random.randn(n)) * 0.01,
            },
            index=dates,
        )
        self.factory.generate_signals(market_data=market_data, features=features)

        realized = np.random.randn(100)
        ic = self.factory.update_factor_ic(
            factor_name="momentum_20", realized_returns=realized
        )
        # May be None if insufficient samples
        assert ic is None or isinstance(ic, float)

    def test_get_top_factors(self):
        """Test get_top_factors returns list."""
        top = self.factory.get_top_factors(top_n=5)
        assert isinstance(top, list)

    def test_factor_correlation_matrix(self):
        """Test get_factor_correlation_matrix returns DataFrame."""
        # Generate signals first to populate factor data
        n = 200
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        market_data = pd.DataFrame(
            {"close": 100 + np.cumsum(np.random.randn(n) * 0.5)},
            index=dates,
        )
        features = pd.DataFrame(
            {
                "returns": np.random.randn(n) * 0.02,
                "volume": np.random.randn(n) * 100 + 1000,
                "volatility": np.abs(np.random.randn(n)) * 0.01,
            },
            index=dates,
        )
        self.factory.generate_signals(market_data=market_data, features=features)
        corr = self.factory.get_factor_correlation_matrix()
        assert isinstance(corr, pd.DataFrame)

    def test_get_status(self):
        """Test get_status returns correct structure."""
        status = self.factory.get_status()
        assert isinstance(status, dict)
        assert "total_factors" in status
        assert "active_factors" in status


class TestFactorLibrary:
    """Tests for the FactorLibrary."""

    def setup_method(self):
        self.library = FactorLibrary()

    def test_initialization(self):
        """Test default initialization."""
        assert self.library is not None
        status = self.library.get_status()
        assert status["total_definitions"] > 0

    def test_get_factor(self):
        def test_get_factor(self):
            """Test get_factor returns FactorDefinition."""
            factor = self.library.get_factor("momentum_20")
            assert factor is not None
            assert isinstance(factor, FactorDefinition)
            # FactorDefinition has .factor (AlphaFactor)
            assert hasattr(factor, "factor")
            assert factor.factor.name == "momentum_20"
    def test_get_nonexistent_factor(self):
        """Test get_factor returns None for nonexistent factor."""
        factor = self.library.get_factor("nonexistent_factor")
        assert factor is None

    def test_get_universe_factors(self):
        """Test get_universe_factors returns list of FactorDefinitions."""
        factors = self.library.get_universe_factors(FactorUniverse.TREND_FOLLOWING)
        assert isinstance(factors, list)
        assert len(factors) > 0
        assert all(isinstance(f, FactorDefinition) for f in factors)

    def test_create_custom_universe(self):
        """Test create_custom_universe returns FactorUniverse.CUSTOM."""
        result = self.library.create_custom_universe(
            name="my_universe",
            factor_names=["momentum_20", "mean_reversion_10"],
        )
        # Returns FactorUniverse.CUSTOM enum value
        assert result == FactorUniverse.CUSTOM

    def test_clone_factor(self):
        """Test clone_factor with overrides."""
        cloned = self.library.clone_factor(
            source_name="ema_cross_12_26",
            new_name="ema_cross_custom",
            overrides={"weight": 2.0},
        )
        assert cloned is not None
        assert isinstance(cloned, FactorDefinition)
        assert cloned.factor.name == "ema_cross_custom"
        assert cloned.factor.weight == 2.0

    def test_get_definitions_by_type(self):
        """Test get_definitions_by_type returns filtered list."""
        momentum_factors = self.library.get_definitions_by_type(FactorType.MOMENTUM)
        assert isinstance(momentum_factors, list)
        assert all(f.factor.factor_type == FactorType.MOMENTUM for f in momentum_factors)

    def test_get_definitions_by_universe(self):
        """Test get_definitions_by_universe returns list."""
        factors = self.library.get_definitions_by_universe(FactorUniverse.TREND_FOLLOWING)
        assert isinstance(factors, list)


class TestAlphaBacktestEngine:
    """Tests for the AlphaBacktestEngine."""

    def setup_method(self):
        self.engine = AlphaBacktestEngine()

    def _create_sample_data(self, n_days: int = 500) -> Tuple[pd.Series, pd.Series]:
        """Create sample factor values and forward returns."""
        dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
        factor_values = pd.Series(np.random.randn(n_days) * 0.1, index=dates)
        forward_returns = pd.Series(np.random.randn(n_days) * 0.02, index=dates)
        return factor_values, forward_returns

    def test_run_backtest(self):
        """Test run_backtest with factor_values and forward_returns."""
        factor_values, forward_returns = self._create_sample_data(500)
        result = asyncio.run(
            self.engine.run_backtest(
                factor_name="test_factor",
                factor_values=factor_values,
                forward_returns=forward_returns,
                symbol="BTC/USDT",
            )
        )
        assert isinstance(result, BacktestResult)
        assert result.factor_name == "test_factor"
        assert result.symbol == "BTC/USDT"

    def test_backtest_metrics(self):
        """Test backtest produces valid PerformanceMetrics."""
        factor_values, forward_returns = self._create_sample_data(500)
        result = asyncio.run(
            self.engine.run_backtest(
                factor_name="test_factor",
                factor_values=factor_values,
                forward_returns=forward_returns,
            )
        )
        metrics = result.metrics
        assert isinstance(metrics, PerformanceMetrics)
        assert isinstance(metrics.sharpe_ratio, float)
        assert isinstance(metrics.total_return, float)
        assert isinstance(metrics.max_drawdown, float)
        assert metrics.total_trades > 0

    def test_run_walk_forward(self):
        """Test run_walk_forward with factor_values and forward_returns."""
        factor_values, forward_returns = self._create_sample_data(500)
        result = asyncio.run(
            self.engine.run_walk_forward(
                factor_name="test_factor",
                factor_values=factor_values,
                forward_returns=forward_returns,
                symbol="BTC/USDT",
                n_splits=5,
            )
        )
        assert isinstance(result, list)
        if result:
            assert isinstance(result[0], BacktestResult)

    def test_get_results_summary(self):
        """Test get_results_summary returns DataFrame."""
        factor_values, forward_returns = self._create_sample_data(500)
        asyncio.run(
            self.engine.run_backtest(
                factor_name="test_factor",
                factor_values=factor_values,
                forward_returns=forward_returns,
            )
        )
        summary = self.engine.get_results_summary()
        assert isinstance(summary, pd.DataFrame)

    def test_get_best_factors(self):
        """Test get_best_factors returns list."""
        factor_values, forward_returns = self._create_sample_data(500)
        asyncio.run(
            self.engine.run_backtest(
                factor_name="test_factor",
                factor_values=factor_values,
                forward_returns=forward_returns,
            )
        )
        best = self.engine.get_best_factors(metric="sharpe_ratio", top_n=5)
        assert isinstance(best, list)


# =============================================================================
# Portfolio Optimization Engine Tests
# =============================================================================


class TestBlackLittermanOptimizer:
    """Tests for the Black-Litterman optimizer."""

    def setup_method(self):
        self.optimizer = BlackLittermanOptimizer()

    def test_optimize_without_views(self):
        """Test optimize with market cap weights and covariance matrix."""
        assets = ["BTC", "ETH", "SOL"]
        market_cap_weights = {"BTC": 0.5, "ETH": 0.3, "SOL": 0.2}
        cov_matrix = pd.DataFrame(
            [
                [0.04, 0.02, 0.01],
                [0.02, 0.09, 0.03],
                [0.01, 0.03, 0.16],
            ],
            index=assets,
            columns=assets,
        )
        result = self.optimizer.optimize(
            market_cap_weights=market_cap_weights,
            covariance_matrix=cov_matrix,
            risk_free_rate=0.05,
        )
        assert isinstance(result, BlackLittermanResult)
        assert isinstance(result.weights, dict)
        assert len(result.weights) == 3
        # Weights should sum to ~1.0
        assert abs(sum(result.weights.values()) - 1.0) < 0.01

    def test_optimize_with_views(self):
        """Test optimize with investor views."""
        assets = ["BTC", "ETH", "SOL"]
        market_cap_weights = {"BTC": 0.5, "ETH": 0.3, "SOL": 0.2}
        cov_matrix = pd.DataFrame(
            [
                [0.04, 0.02, 0.01],
                [0.02, 0.09, 0.03],
                [0.01, 0.03, 0.16],
            ],
            index=assets,
            columns=assets,
        )
        views = [
            InvestorView(asset_names=["BTC"], view_type="absolute", expected_return=0.15, confidence=0.6),
            InvestorView(asset_names=["ETH"], view_type="absolute", expected_return=0.10, confidence=0.5),
        ]
        result = self.optimizer.optimize(
            market_cap_weights=market_cap_weights,
            covariance_matrix=cov_matrix,
            views=views,
            risk_free_rate=0.05,
        )
        assert isinstance(result, BlackLittermanResult)
        assert abs(sum(result.weights.values()) - 1.0) < 0.01

    def test_compute_view_sensitivity(self):
        """Test compute_view_sensitivity returns DataFrame."""
        assets = ["BTC", "ETH", "SOL"]
        market_cap_weights = {"BTC": 0.5, "ETH": 0.3, "SOL": 0.2}
        cov_matrix = pd.DataFrame(
            [
                [0.04, 0.02, 0.01],
                [0.02, 0.09, 0.03],
                [0.01, 0.03, 0.16],
            ],
            index=assets,
            columns=assets,
        )
        views = [
            InvestorView(asset_names=["BTC"], view_type="absolute", expected_return=0.15, confidence=0.6),
        ]
        sensitivity = self.optimizer.compute_view_sensitivity(
            market_cap_weights=market_cap_weights,
            covariance_matrix=cov_matrix,
            base_views=views,
        )
        assert isinstance(sensitivity, pd.DataFrame)


class TestHRPOptimizer:
    """Tests for the Hierarchical Risk Parity optimizer."""

    def setup_method(self):
        self.optimizer = HRPOptimizer()

    def test_optimize(self):
        """Test optimize returns HRPResult with weights."""
        n_assets = 5
        n_days = 500
        returns = pd.DataFrame(
            {f"asset_{i}": np.random.randn(n_days) * 0.02 for i in range(n_assets)}
        )
        result = self.optimizer.optimize(returns=returns)
        assert isinstance(result, HRPResult)
        assert isinstance(result.weights, dict)
        assert len(result.weights) == n_assets
        assert abs(sum(result.weights.values()) - 1.0) < 0.01

    def test_weights_non_negative(self):
        """Test all weights are non-negative."""
        returns = pd.DataFrame(
            {f"asset_{i}": np.random.randn(500) * 0.02 for i in range(5)}
        )
        result = self.optimizer.optimize(returns=returns)
        assert all(w >= 0 for w in result.weights.values())

    def test_diversification_ratio(self):
        """Test diversification_ratio is present."""
        returns = pd.DataFrame(
            {f"asset_{i}": np.random.randn(500) * 0.02 for i in range(5)}
        )
        result = self.optimizer.optimize(returns=returns)
        assert hasattr(result, "diversification_ratio")
        assert isinstance(result.diversification_ratio, float)

    def test_clustering(self):
        """Test clusters are present."""
        returns = pd.DataFrame(
            {f"asset_{i}": np.random.randn(500) * 0.02 for i in range(5)}
        )
        result = self.optimizer.optimize(returns=returns)
        assert hasattr(result, "clusters")
        assert isinstance(result.clusters, list)


class TestKellySizing:
    """Tests for the Kelly Criterion position sizer."""

    def setup_method(self):
        self.sizer = KellySizing()

    def test_binary_kelly(self):
        """Test compute_binary_kelly with edge."""
        result = self.sizer.compute_binary_kelly(
            win_probability=0.6, win_loss_ratio=2.0
        )
        assert isinstance(result, KellyResult)
        assert result.optimal_fraction > 0
        assert result.optimal_fraction <= 1.0

    def test_binary_kelly_no_edge(self):
        """Test compute_binary_kelly with no edge returns 0."""
        result = self.sizer.compute_binary_kelly(
            win_probability=0.3, win_loss_ratio=1.0
        )
        assert isinstance(result, KellyResult)
        assert result.optimal_fraction == 0.0

    def test_gaussian_kelly(self):
        """Test compute_gaussian_kelly."""
        result = self.sizer.compute_gaussian_kelly(
            expected_return=0.15, volatility=0.20, risk_free_rate=0.05
        )
        assert isinstance(result, KellyResult)
        assert result.optimal_fraction > 0

    def test_multi_asset_kelly(self):
        """Test compute_multi_asset_kelly returns dict."""
        expected_returns = np.array([0.15, 0.12, 0.20])
        cov_matrix = np.array([
            [0.04, 0.02, 0.01],
            [0.02, 0.09, 0.03],
            [0.01, 0.03, 0.16],
        ])
        weights = self.sizer.compute_multi_asset_kelly(
            expected_returns=expected_returns,
            covariance_matrix=cov_matrix,
            risk_free_rate=0.05,
        )
        assert isinstance(weights, dict)
        assert len(weights) == 3

    def test_regime_multiplier(self):
        """Test apply_regime_multiplier adjusts fraction."""
        base = 0.25
        adjusted = self.sizer.apply_regime_multiplier(
            base_fraction=base, regime="bull"
        )
        assert isinstance(adjusted, float)
        # Bull regime should increase or maintain fraction
        assert adjusted >= 0

    def test_compute_optimal_fraction(self):
        """Test compute_optimal_fraction returns KellyResult."""
        result = self.sizer.compute_optimal_fraction(
            expected_return=0.15,
            volatility=0.20,
            win_rate=0.55,
            risk_free_rate=0.05,
            regime="bull",
        )
        assert isinstance(result, KellyResult)
        assert result.optimal_fraction > 0
        assert result.suggested_fraction > 0


class TestMPTOptimizer:
    """Tests for the Mean-Variance optimizer."""

    def setup_method(self):
        self.optimizer = MPTOptimizer()

    def _sample_data(self, n_assets=5):
        """Create sample expected returns and covariance."""
        np.random.seed(42)
        expected_returns = np.array([0.12, 0.15, 0.10, 0.08, 0.18][:n_assets])
        # Create a valid PSD covariance matrix
        A = np.random.randn(n_assets, n_assets) * 0.1
        cov = A @ A.T + np.eye(n_assets) * 0.01
        assets = [f"asset_{i}" for i in range(n_assets)]
        return expected_returns, cov, assets

    def test_max_sharpe(self):
        """Test max_sharpe returns MPTOptimizationResult."""
        expected_returns, cov, assets = self._sample_data()
        result = self.optimizer.max_sharpe(
            expected_returns=expected_returns,
            covariance=cov,
            risk_free_rate=0.05,
            assets=assets,
        )
        assert isinstance(result, MPTOptimizationResult)
        assert isinstance(result.weights, dict)
        assert len(result.weights) == len(assets)
        assert abs(sum(result.weights.values()) - 1.0) < 0.01

    def test_min_volatility(self):
        """Test min_volatility returns MPTOptimizationResult."""
        expected_returns, cov, assets = self._sample_data()
        result = self.optimizer.min_volatility(
            expected_returns=expected_returns,
            covariance=cov,
            risk_free_rate=0.05,
            assets=assets,
        )
        assert isinstance(result, MPTOptimizationResult)
        assert abs(sum(result.weights.values()) - 1.0) < 0.01

    def test_risk_parity(self):
        """Test risk_parity returns MPTOptimizationResult."""
        expected_returns, cov, assets = self._sample_data()
        result = self.optimizer.risk_parity(
            expected_returns=expected_returns,
            covariance=cov,
            risk_free_rate=0.05,
            assets=assets,
        )
        assert isinstance(result, MPTOptimizationResult)
        assert abs(sum(result.weights.values()) - 1.0) < 0.01

    def test_max_diversification(self):
        """Test max_diversification returns MPTOptimizationResult."""
        expected_returns, cov, assets = self._sample_data()
        result = self.optimizer.max_diversification(
            expected_returns=expected_returns,
            covariance=cov,
            risk_free_rate=0.05,
            assets=assets,
        )
        assert isinstance(result, MPTOptimizationResult)
        assert abs(sum(result.weights.values()) - 1.0) < 0.01

    def test_target_return(self):
        """Test target_return with target parameter."""
        expected_returns, cov, assets = self._sample_data()
        result = self.optimizer.target_return(
            expected_returns=expected_returns,
            covariance=cov,
            target=0.12,
            risk_free_rate=0.05,
            assets=assets,
        )
        assert isinstance(result, MPTOptimizationResult)
        assert abs(sum(result.weights.values()) - 1.0) < 0.01

    def test_efficient_frontier(self):
        """Test compute_efficient_frontier returns list of dicts."""
        expected_returns, cov, assets = self._sample_data()
        frontier = self.optimizer.compute_efficient_frontier(
            expected_returns=expected_returns,
            covariance=cov,
            risk_free_rate=0.05,
        )
        assert isinstance(frontier, list)
        if frontier:
            assert isinstance(frontier[0], dict)


# =============================================================================
# Market Microstructure Layer Tests
# =============================================================================


class TestOrderFlowAnalyzer:
    """Tests for the OrderFlowAnalyzer."""

    def setup_method(self):
        self.analyzer = OrderFlowAnalyzer()

    def test_initialization(self):
        """Test default initialization."""
        assert self.analyzer is not None
        assert hasattr(self.analyzer, "_classification_method")
        assert self.analyzer._classification_method == "hybrid"

    def test_process_trade_buy(self):
        """Test process_trade with buy-side trade."""
        now = datetime.utcnow()
        result = self.analyzer.process_trade(
            price=50000.0,
            volume=1.5,
            timestamp=now,
            bid=49990.0,
            ask=50010.0,
            trade_id="trade_001",
        )
        # First trade may return None if no previous state for imbalance
        if result is not None:
            assert isinstance(result, OrderFlowImbalance)
            assert result.direction == TradeDirection.BUY

    def test_process_trade_sell(self):
        """Test process_trade with sell-side trade."""
        now = datetime.utcnow()
        # Process a buy first to establish state
        self.analyzer.process_trade(
            price=50000.0, volume=1.0, timestamp=now - timedelta(seconds=1),
            bid=49990.0, ask=50010.0, trade_id="trade_001",
        )
        result = self.analyzer.process_trade(
            price=49980.0,
            volume=2.0,
            timestamp=now,
            bid=49970.0,
            ask=49990.0,
            trade_id="trade_002",
        )
        if result is not None:
            assert isinstance(result, OrderFlowImbalance)

    def test_get_order_flow_signal(self):
        """Test get_order_flow_signal returns correct structure."""
        now = datetime.utcnow()
        self.analyzer.process_trade(
            price=50000.0, volume=1.0, timestamp=now,
            bid=49990.0, ask=50010.0, trade_id="trade_001",
        )
        self.analyzer.process_trade(
            price=50005.0, volume=2.0, timestamp=now + timedelta(seconds=1),
            bid=49995.0, ask=50015.0, trade_id="trade_002",
        )
        signal = self.analyzer.get_order_flow_signal()
        assert isinstance(signal, dict)
        assert "signal" in signal
        assert "strength" in signal
        assert "direction" in signal

    def test_get_order_flow_signal_empty(self):
        """Test get_order_flow_signal with no trades."""
        signal = self.analyzer.get_order_flow_signal()
        assert isinstance(signal, dict)
        assert signal["signal"] == 0.0

    def test_get_volume_weighted_order_flow(self):
        """Test get_volume_weighted_order_flow returns dict."""
        now = datetime.utcnow()
        self.analyzer.process_trade(
            price=50000.0, volume=1.0, timestamp=now,
            bid=49990.0, ask=50010.0, trade_id="trade_001",
        )
        self.analyzer.process_trade(
            price=50010.0, volume=3.0, timestamp=now + timedelta(seconds=1),
            bid=50000.0, ask=50020.0, trade_id="trade_002",
        )
        vw_flow = self.analyzer.get_volume_weighted_order_flow()
        assert isinstance(vw_flow, dict)
        assert "vwap_buy" in vw_flow
        assert "vwap_sell" in vw_flow

    def test_detect_order_flow_divergence(self):
        """Test detect_order_flow_divergence returns dict."""
        now = datetime.utcnow()
        self.analyzer.process_trade(
            price=50000.0, volume=1.0, timestamp=now,
            bid=49990.0, ask=50010.0, trade_id="trade_001",
        )
        self.analyzer.process_trade(
            price=50010.0, volume=2.0, timestamp=now + timedelta(seconds=1),
            bid=50000.0, ask=50020.0, trade_id="trade_002",
        )
        divergence = self.analyzer.detect_order_flow_divergence(price_change_pct=2.0)
        assert isinstance(divergence, dict)
        assert "divergence" in divergence
        assert "type" in divergence

    def test_get_trade_flow_metrics(self):
        """Test get_trade_flow_metrics returns dict."""
        now = datetime.utcnow()
        self.analyzer.process_trade(
            price=50000.0, volume=1.0, timestamp=now,
            bid=49990.0, ask=50010.0, trade_id="trade_001",
        )
        self.analyzer.process_trade(
            price=50010.0, volume=2.0, timestamp=now + timedelta(seconds=1),
            bid=50000.0, ask=50020.0, trade_id="trade_002",
        )
        metrics = self.analyzer.get_trade_flow_metrics()
        assert isinstance(metrics, dict)
        assert "total_trades" in metrics
        assert "avg_trade_size" in metrics

    def test_tick_rule_classification(self):
        """Test tick rule classification."""
        now = datetime.utcnow()
        # Trade at higher price = buy (uptick)
        result1 = self.analyzer.process_trade(
            price=50000.0, volume=1.0, timestamp=now,
            trade_id="trade_001",
        )
        # Trade at even higher price = buy (uptick)
        result2 = self.analyzer.process_trade(
            price=50010.0, volume=1.0, timestamp=now + timedelta(seconds=1),
            trade_id="trade_002",
        )
        if result2 is not None:
            # OrderFlowImbalance has imbalance_ratio, not direction
            assert result2.imbalance_ratio > 0  # Positive = more buy volume

    def test_reset(self):
        """Test reset clears state."""
        now = datetime.utcnow()
        self.analyzer.process_trade(
            price=50000.0, volume=1.0, timestamp=now,
            bid=49990.0, ask=50010.0, trade_id="trade_001",
        )
        self.analyzer.reset()
        status = self.analyzer.get_status()
        assert status["total_trades_processed"] == 0


class TestSpoofingDetector:
    """Tests for the SpoofingDetector."""

    def setup_method(self):
        self.detector = SpoofingDetector()

    def test_initialization(self):
        """Test default initialization."""
        assert self.detector is not None
        assert self.detector._spoof_size_threshold == 5.0
        assert self.detector._spoof_cancel_time_ms == 500

    def test_process_order_book(self):
        """Test process_order_book returns None for normal book."""
        now = datetime.utcnow()
        bids = [(100.0, 1.0), (99.5, 2.0), (99.0, 1.5)]
        asks = [(101.0, 1.0), (101.5, 2.0), (102.0, 1.5)]
        alert = self.detector.process_order_book(
            symbol="BTC/USDT",
            bids=bids,
            asks=asks,
            timestamp=now,
        )
        # Normal book should not trigger alert
        assert alert is None

    def test_process_cancel_normal(self):
        """Test process_cancel returns None for normal cancel."""
        now = datetime.utcnow()
        # First process a trade to set avg order size
        self.detector.process_trade(
            symbol="BTC/USDT", price=100.0, size=1.0,
            buyer_id="buyer1", seller_id="seller1", timestamp=now,
        )
        alert = self.detector.process_cancel(
            symbol="BTC/USDT",
            order_id="order_001",
            price=100.0,
            size=1.0,
            timestamp=now,
            time_since_placement_ms=10000,  # 10 seconds, not suspicious
        )
        assert alert is None

    def test_process_cancel_suspicious(self):
        """Test process_cancel detects spoofing."""
        now = datetime.utcnow()
        # Set avg order size by processing trades
        for i in range(5):
            self.detector.process_trade(
                symbol="BTC/USDT", price=100.0, size=1.0,
                buyer_id=f"buyer{i}", seller_id=f"seller{i}",
                timestamp=now - timedelta(seconds=10 - i),
            )
        # Large order canceled quickly
        alert = self.detector.process_cancel(
            symbol="BTC/USDT",
            order_id="order_001",
            price=100.0,
            size=10.0,  # 10x avg size
            timestamp=now,
            time_since_placement_ms=100,  # 100ms - very fast
        )
        assert alert is not None
        assert isinstance(alert, SpoofingAlert)
        assert alert.manipulation_type == ManipulationType.SPOOFING

    def test_detect_wash_trading(self):
        """Test process_trade detects wash trading."""
        now = datetime.utcnow()
        # Self-trade (same buyer and seller)
        alert = self.detector.process_trade(
            symbol="BTC/USDT",
            price=100.0,
            size=1.0,
            buyer_id="same_party",
            seller_id="same_party",
            timestamp=now,
        )
        assert alert is not None
        assert alert.manipulation_type == ManipulationType.WASH_TRADING

    def test_get_recent_alerts(self):
        """Test get_recent_alerts returns list."""
        alerts = self.detector.get_recent_alerts(limit=10)
        assert isinstance(alerts, list)

    def test_get_alert_summary(self):
        """Test get_alert_summary returns correct structure."""
        summary = self.detector.get_alert_summary()
        assert isinstance(summary, dict)
        assert "total_alerts" in summary
        assert "by_type" in summary

    def test_get_status(self):
        """Test get_status returns correct structure."""
        status = self.detector.get_status()
        assert isinstance(status, dict)
        assert "total_alerts" in status
        assert "tracked_symbols" in status

    def test_reset(self):
        """Test reset clears state."""
        now = datetime.utcnow()
        self.detector.process_trade(
            symbol="BTC/USDT", price=100.0, size=1.0,
            buyer_id="buyer1", seller_id="seller1", timestamp=now,
        )
        self.detector.reset()
        status = self.detector.get_status()
        assert status["total_alerts"] == 0


class TestLiquidityAnalyzer:
    """Tests for the LiquidityAnalyzer."""

    def setup_method(self):
        self.analyzer = LiquidityAnalyzer()

    def test_initialization(self):
        """Test default initialization."""
        assert self.analyzer is not None
        assert self.analyzer._depth_levels == 10

    def test_analyze_depth(self):
        """Test analyze_depth returns MarketDepth."""
        now = datetime.utcnow()
        bids = [(100.0, 1.0), (99.5, 2.0), (99.0, 1.5)]
        asks = [(101.0, 1.0), (101.5, 2.0), (102.0, 1.5)]
        depth = self.analyzer.analyze_depth(
            symbol="BTC/USDT",
            bids=bids,
            asks=asks,
            timestamp=now,
        )
        assert isinstance(depth, MarketDepth)
        assert depth.symbol == "BTC/USDT"
        assert depth.total_bid_volume > 0
        assert depth.total_ask_volume > 0

    def test_analyze_depth_empty_raises(self):
        """Should raise ValueError for empty order book."""
        now = datetime.utcnow()
        with pytest.raises(ValueError):
            self.analyzer.analyze_depth(
                symbol="BTC/USDT",
                bids=[],
                asks=[],
                timestamp=now,
            )

    def test_analyze_spread(self):
        """Test analyze_spread returns dict."""
        now = datetime.utcnow()
        result = self.analyzer.analyze_spread(
            symbol="BTC/USDT",
            best_bid=100.0,
            best_ask=101.0,
            timestamp=now,
        )
        assert isinstance(result, dict)
        assert "quoted_spread_bps" in result
        assert result["quoted_spread_bps"] > 0

    def test_analyze_spread_with_trade(self):
        """Test analyze_spread with trade price."""
        now = datetime.utcnow()
        result = self.analyzer.analyze_spread(
            symbol="BTC/USDT",
            best_bid=100.0,
            best_ask=101.0,
            timestamp=now,
            trade_price=100.5,
        )
        assert isinstance(result, dict)
        assert result["effective_spread_bps"] is not None

    def test_estimate_slippage(self):
        """Test estimate_slippage returns dict."""
        bids = [(100.0, 1.0), (99.5, 2.0), (99.0, 3.0)]
        asks = [(101.0, 1.0), (101.5, 2.0), (102.0, 3.0)]
        result = self.analyzer.estimate_slippage(
            symbol="BTC/USDT",
            order_size=1.0,
            side="buy",
            bids=bids,
            asks=asks,
        )
        assert isinstance(result, dict)
        assert "slippage_bps" in result
        assert "avg_fill_price" in result

    def test_estimate_slippage_large_order(self):
        """Test estimate_slippage with large order."""
        bids = [(100.0, 1.0), (99.5, 2.0)]
        asks = [(101.0, 1.0), (101.5, 2.0)]
        result = self.analyzer.estimate_slippage(
            symbol="BTC/USDT",
            order_size=10.0,
            side="buy",
            bids=bids,
            asks=asks,
        )
        assert isinstance(result, dict)
        assert result["slippage_bps"] > 0

    def test_measure_resilience(self):
        """Test measure_resilience returns dict."""
        now = datetime.utcnow()
        # Need depth history first
        bids = [(100.0, 1.0), (99.5, 2.0)]
        asks = [(101.0, 1.0), (101.5, 2.0)]
        self.analyzer.analyze_depth(
            symbol="BTC/USDT", bids=bids, asks=asks, timestamp=now - timedelta(seconds=10),
        )
        self.analyzer.analyze_depth(
            symbol="BTC/USDT", bids=bids, asks=asks, timestamp=now,
        )
        result = self.analyzer.measure_resilience(
            symbol="BTC/USDT",
            trade_price=100.5,
            trade_size=1.0,
            timestamp=now,
        )
        assert isinstance(result, dict)
        assert "resilience_score" in result

    def test_compute_liquidity_score(self):
        """Test compute_liquidity_score returns LiquidityScore."""
        now = datetime.utcnow()
        bids = [(100.0, 10.0), (99.5, 20.0), (99.0, 15.0)]
        asks = [(101.0, 10.0), (101.5, 20.0), (102.0, 15.0)]
        score = self.analyzer.compute_liquidity_score(
            symbol="BTC/USDT",
            bids=bids,
            asks=asks,
            timestamp=now,
        )
        assert isinstance(score, LiquidityScore)
        assert score.symbol == "BTC/USDT"
        assert 0.0 <= score.overall_score <= 1.0

    def test_compute_liquidity_score_empty_raises(self):
        """Should raise ValueError for empty order book."""
        now = datetime.utcnow()
        with pytest.raises(ValueError):
            self.analyzer.compute_liquidity_score(
                symbol="BTC/USDT",
                bids=[],
                asks=[],
                timestamp=now,
            )

    def test_get_liquidity_signal(self):
        """Test get_liquidity_signal returns dict."""
        now = datetime.utcnow()
        bids = [(100.0, 10.0), (99.5, 20.0)]
        asks = [(101.0, 10.0), (101.5, 20.0)]
        self.analyzer.compute_liquidity_score(
            symbol="BTC/USDT", bids=bids, asks=asks, timestamp=now,
        )
        signal = self.analyzer.get_liquidity_signal(symbol="BTC/USDT")
        assert isinstance(signal, dict)
        assert "signal" in signal
        assert "tier" in signal

    def test_get_liquidity_signal_no_data(self):
        """Test get_liquidity_signal with no data."""
        signal = self.analyzer.get_liquidity_signal(symbol="UNKNOWN")
        assert isinstance(signal, dict)
        assert signal["tier"] == "unknown"

    def test_get_liquidity_summary(self):
        """Test get_liquidity_summary returns dict."""
        now = datetime.utcnow()
        bids = [(100.0, 10.0), (99.5, 20.0)]
        asks = [(101.0, 10.0), (101.5, 20.0)]
        self.analyzer.compute_liquidity_score(
            symbol="BTC/USDT", bids=bids, asks=asks, timestamp=now,
        )
        summary = self.analyzer.get_liquidity_summary(symbol="BTC/USDT")
        assert isinstance(summary, dict)
        assert "tier" in summary
        assert "overall_score" in summary

    def test_get_status(self):
        """Test get_status returns correct structure."""
        status = self.analyzer.get_status()
        assert isinstance(status, dict)
        assert "tracked_symbols" in status

    def test_reset(self):
        """Test reset clears state."""
        now = datetime.utcnow()
        bids = [(100.0, 10.0), (99.5, 20.0)]
        asks = [(101.0, 10.0), (101.5, 20.0)]
        self.analyzer.compute_liquidity_score(
            symbol="BTC/USDT", bids=bids, asks=asks, timestamp=now,
        )
        self.analyzer.reset()
        status = self.analyzer.get_status()
        assert len(status["tracked_symbols"]) == 0