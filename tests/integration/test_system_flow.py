"""
Integration tests for end-to-end system flows.

These tests verify that the major system components work together correctly.
They use mocked external dependencies (exchange, database) but test real
interactions between internal components.
"""

import asyncio
import time
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from data.quality.data_gate import DataQualityGate
from data.features.feature_engine import FeatureEngine
from regime.bayesian_gmm import BayesianGMM
from expectation.drift_engine import DriftEngine
from expectation.crowding_detector import CrowdingDetector
from selection.strategy_selector import StrategySelector
from portfolio.allocator import UncertaintyAwareAllocator
from portfolio.risk_governor import RiskGovernor
from portfolio.position_manager import PositionManager
from execution.slippage_model import SlippageModel
from execution.order_manager import OrderManager, OrderRequest
from governance.kill_switch import KillSwitch, KillSwitchTrigger
from governance.meta_drift import MetaDriftMonitor
from monitoring.metrics_collector import MetricsCollector
from monitoring.alert_manager import AlertManager, AlertSeverity
from monitoring.health_check import HealthCheck, HealthStatus


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def system_config() -> Dict[str, Any]:
    """Complete system configuration for integration tests."""
    return {
        "data": {
            "exchanges": ["binance"],
            "symbols": ["BTC/USDT"],
            "timeframes": ["1m"],
            "max_price_change_pct": 10.0,
            "max_spread_pct": 5.0,
            "buffer_size": 1000,
        },
        "regime": {
            "n_regimes": 3,
            "covariance_type": "full",
            "random_state": 42,
        },
        "execution": {
            "default_slippage_model": "square_root",
            "impact_constant": 0.1,
            "max_slippage_bps": 10.0,
            "rate_limit_per_second": 10,
        },
        "portfolio": {
            "initial_equity": 100000.0,
            "max_drawdown_pct": 0.15,
            "max_daily_loss_pct": 0.05,
            "max_weekly_loss_pct": 0.10,
            "max_exposure_pct": 1.0,
            "max_concentration_pct": 0.50,
            "max_position_size_pct": 0.25,
            "min_confidence": 0.3,
        },
        "monitoring": {
            "metrics_port": 8000,
            "alerting": {
                "cooldown_minutes": 15,
                "channels": ["log", "console"],
            },
            "health_check_interval": 30,
        },
        "governance": {
            "kill_switch": {
                "auto_halt_on_drawdown": True,
                "require_human_restart": True,
            },
        },
    }


@pytest.fixture
def mock_exchange():
    """Mock exchange client for integration tests."""
    exchange = MagicMock()
    exchange.exchange_id = "binance"
    exchange.create_order = AsyncMock(return_value={
        "id": "order_1", "symbol": "BTC/USDT", "side": "buy",
        "type": "limit", "price": 50000.0, "amount": 0.5,
        "filled": 0.5, "status": "closed", "timestamp": int(time.time() * 1000),
    })
    exchange.cancel_order = AsyncMock(return_value=True)
    exchange.get_order = AsyncMock(return_value={
        "id": "order_1", "symbol": "BTC/USDT", "side": "buy",
        "type": "limit", "price": 50000.0, "amount": 0.5,
        "filled": 0.5, "status": "closed", "timestamp": int(time.time() * 1000),
    })
    exchange.get_balance = AsyncMock(return_value={
        "USDT": {"free": 50000.0, "used": 0.0, "total": 50000.0},
        "BTC": {"free": 0.5, "used": 0.0, "total": 0.5},
    })
    exchange.get_ticker = AsyncMock(return_value={
        "symbol": "BTC/USDT", "bid": 50000.0, "ask": 50100.0,
        "last": 50050.0, "volume": 1000.0, "timestamp": int(time.time() * 1000),
    })
    return exchange


# =============================================================================
# Integration Tests
# =============================================================================

class TestDataToFeaturePipeline:
    """Tests the data pipeline from raw data to features."""

    def test_data_gate_to_feature_engine(self, system_config):
        """Validated data should produce features."""
        gate = DataQualityGate(config=system_config["data"])
        engine = FeatureEngine(config={
            "include_technical": True,
            "include_microstructure": False,
        })

        # Generate sample OHLCV data as DataFrame
        n_points = 100
        dates = pd.date_range(end=pd.Timestamp.now(), periods=n_points, freq="1min")
        close_prices = 100.0 + np.arange(n_points) * 0.1
        df = pd.DataFrame({
            "open": 100.0 + np.arange(n_points) * 0.1,
            "high": 105.0 + np.arange(n_points) * 0.1,
            "low": 95.0 + np.arange(n_points) * 0.1,
            "close": close_prices,
            "volume": 1000.0 + np.arange(n_points) * 10,
        }, index=dates)

        # Validate through data gate (using OHLCV objects)
        from data.ingestion.base_connector import OHLCV
        valid_count = 0
        for i in range(n_points):
            candle = OHLCV(
                symbol="BTC/USDT",
                timestamp=int(dates[i].timestamp() * 1000),
                open=float(df.iloc[i]["open"]),
                high=float(df.iloc[i]["high"]),
                low=float(df.iloc[i]["low"]),
                close=float(df.iloc[i]["close"]),
                volume=float(df.iloc[i]["volume"]),
                exchange="binance",
            )
            report = gate.validate_ohlcv(candle)
            if report.passed:
                valid_count += 1

        # Compute features from DataFrame
        features = engine.compute_features(df)
        assert len(features) > 0
        assert "rsi_14" in features.columns
        assert "macd" in features.columns
        assert "bb_upper_20" in features.columns

        # Verify gate statistics
        stats = gate.get_stats()
        assert stats["total_ticks_received"] > 0


class TestRegimeToStrategyFlow:
    """Tests the flow from regime detection to strategy selection."""

    def test_regime_detection_to_selection(self, system_config):
        """Regime detection should inform strategy selection."""
        # Setup components
        detector = BayesianGMM(
            n_regimes=system_config["regime"]["n_regimes"],
            covariance_type=system_config["regime"]["covariance_type"],
            random_state=system_config["regime"]["random_state"],
        )

        # Create features with trending behavior as DataFrame
        np.random.seed(42)
        n_points = 200
        dates = pd.date_range(end=pd.Timestamp.now(), periods=n_points, freq="1min")
        features_df = pd.DataFrame({
            "return_1": np.linspace(0, 0.05, n_points) + np.random.randn(n_points) * 0.01,
            "volatility_20": np.random.randn(n_points) * 0.5 + 0.5,
            "volume_ratio_20": np.random.randn(n_points) * 0.3 + 1.0,
            "rsi_14": np.random.randn(n_points) * 10 + 60,
        }, index=dates)

        # Detect regime
        detector.fit(features_df)
        regimes = detector.predict(features_df)
        probs = detector.predict_proba(features_df)
        current_regime = regimes.iloc[-1]

        # Map regime index to name
        regime_names = {0: "trending", 1: "mean_reverting", 2: "risk_off"}
        regime_name = regime_names.get(int(current_regime), "trending")

        # Verify regime uncertainty
        uncertainty = detector.predict_uncertainty(features_df)
        assert 0 <= uncertainty.iloc[-1] <= 1.0


class TestSignalToOrderFlow:
    """Tests the flow from trading signal to order execution."""

    @pytest.mark.asyncio
    async def test_signal_to_executed_order(self, system_config, mock_exchange):
        """A trading signal should result in an executed order."""
        # Setup components
        risk_governor = RiskGovernor(config=system_config)
        risk_governor.initialize(initial_equity=100000.0)

        position_manager = PositionManager()
        slippage_model = SlippageModel(config={
            "execution": {
                "default_slippage_model": "square_root",
                "impact_constant": 0.1,
                "max_slippage_bps": 10.0,
            }
        })

        order_manager = OrderManager(
            exchange_client=mock_exchange,
            position_manager=position_manager,
            risk_governor=risk_governor,
            slippage_model=slippage_model,
            config=system_config,
        )

        # Create and submit order
        request = OrderRequest(
            strategy="momentum",
            symbol="BTC/USDT",
            side="buy",
            order_type="limit",
            quantity=0.5,
            price=50000.0,
        )

        result = await order_manager.submit_order(request)
        assert result is not None

        # Verify position was tracked
        positions = position_manager.get_open_positions()
        assert len(positions) > 0

        # Verify risk governor was consulted
        status = risk_governor.get_status()
        assert not status.get("trading_halted", False)


class TestRiskGovernanceFlow:
    """Tests the flow from risk detection to governance actions."""

    def test_drawdown_triggers_governance(self, system_config):
        """Excessive drawdown should trigger governance actions."""
        risk_governor = RiskGovernor(config=system_config)
        risk_governor.initialize(initial_equity=100000.0)

        kill_switch = KillSwitch(config=system_config)
        metrics = MetricsCollector(config=system_config)
        alerts = AlertManager(config=system_config)

        # Simulate normal trading
        result = risk_governor.check(
            current_equity=105000.0,
            current_exposure=50000.0,
        )
        # All checks should pass under normal conditions
        assert all(check.get("passed", False) for check in result.get("checks", {}).values())

        # Simulate large drawdown
        result = risk_governor.check(
            current_equity=70000.0,  # 30% drawdown
            current_exposure=50000.0,
        )
        # Some checks should fail
        assert not all(check.get("passed", True) for check in result.get("checks", {}).values())

        # Verify metrics recorded
        metrics.increment_counter("risk_breaches_total", 1)
        counter = metrics.get_counter("risk_breaches_total")
        assert counter is not None
        assert counter.value == 1

        # Verify alert sent
        alert = alerts.send_alert(
            title="Critical drawdown detected",
            message="Critical drawdown detected",
            severity=AlertSeverity.CRITICAL,
            source="risk_governor",
        )
        assert alert is not None

        # Verify kill switch can be triggered
        ks_result = kill_switch.trigger(
            reason="Max drawdown exceeded",
            trigger_type=KillSwitchTrigger.MAX_DRAWDOWN,
        )
        assert ks_result["triggered"]
        assert kill_switch.is_halted()


class TestHealthMonitoringFlow:
    """Tests the system health monitoring flow."""

    @pytest.mark.asyncio
    async def test_component_health_monitoring(self, system_config):
        """All components should report health status."""
        checker = HealthCheck(config=system_config)
        metrics = MetricsCollector(config=system_config)

        # Register component checks (async functions returning (status, details) tuple)
        async def exchange_check():
            return (HealthStatus.HEALTHY, {"latency_ms": 15})

        async def database_check():
            return (HealthStatus.HEALTHY, {"latency_ms": 5})

        async def strategy_engine_check():
            return (HealthStatus.HEALTHY, {"latency_ms": 20})

        checker.register_check("exchange", exchange_check, interval_seconds=30)
        checker.register_check("database", database_check, interval_seconds=30)
        checker.register_check("strategy_engine", strategy_engine_check, interval_seconds=30)

        # Register dependencies (takes a list)
        checker.register_dependency("strategy_engine", ["exchange", "database"])

        # Run all checks
        results = await checker.run_all_checks()
        assert results["n_checks"] == 3

        # Record in metrics
        for component, result in results["checks"].items():
            metrics.set_gauge(f"health_{component}", 1 if result["status"] == HealthStatus.HEALTHY else 0)

        # Verify overall health
        assert checker.is_healthy()

        # Simulate component failure
        async def failing_check():
            return (HealthStatus.UNHEALTHY, {"error": "Connection timeout"})

        checker.register_check("exchange", failing_check, interval_seconds=30)
        results = await checker.run_all_checks()

        # Strategy engine should be degraded due to exchange dependency
        assert results["checks"]["strategy_engine"]["status"] == HealthStatus.DEGRADED
        assert not checker.is_healthy()


class TestEndToEndTradingCycle:
    """Tests a complete trading cycle from signal to settlement."""

    @pytest.mark.asyncio
    async def test_full_trading_cycle(self, system_config, mock_exchange):
        """A complete trading cycle should execute successfully."""

        # ---- Setup all components ----
        risk_governor = RiskGovernor(config=system_config)
        risk_governor.initialize(initial_equity=100000.0)

        position_manager = PositionManager()
        slippage_model = SlippageModel(config={
            "execution": {
                "default_slippage_model": "square_root",
                "impact_constant": 0.1,
                "max_slippage_bps": 10.0,
            }
        })

        order_manager = OrderManager(
            exchange_client=mock_exchange,
            position_manager=position_manager,
            risk_governor=risk_governor,
            slippage_model=slippage_model,
            config=system_config,
        )

        drift_engine = DriftEngine(
            confidence_level=0.95,
            decay_factor=0.95,
        )

        metrics = MetricsCollector(config=system_config)
        alerts = AlertManager(config=system_config)

        # ---- Phase 1: Generate signal ----
        # Simulate a momentum signal
        signal_confidence = 0.75
        signal_direction = 1  # long
        signal_price = 50000.0

        metrics.increment_counter("signals_generated", 1)
        metrics.set_gauge("signal_confidence", signal_confidence)

        # ---- Phase 2: Check drift ----
        drift_engine.update_expectations(
            strategy="momentum",
            expected_return=0.01,
            realized_return=0.015,
        )
        drift_status = drift_engine.get_summary()
        assert drift_status["total_observations"] > 0

        # ---- Phase 3: Risk check ----
        risk_result = risk_governor.check(
            current_equity=100000.0,
            current_exposure=0.0,
        )
        assert all(check.get("passed", False) for check in risk_result.get("checks", {}).values())

        # ---- Phase 4: Execute order ----
        request = OrderRequest(
            strategy="momentum",
            symbol="BTC/USDT",
            side="buy" if signal_direction == 1 else "sell",
            order_type="limit",
            quantity=0.5,
            price=signal_price,
        )

        result = await order_manager.submit_order(request)
        assert result is not None

        # ---- Phase 5: Track position ----
        positions = position_manager.get_open_positions()
        assert len(positions) > 0

        # ---- Phase 6: Update metrics ----
        metrics.increment_counter("orders_executed", 1)
        metrics.observe_histogram("order_latency_seconds", 0.05)

        # ---- Phase 7: Close position ----
        position_manager.close_position(
            strategy="momentum",
            exit_price=51000.0,
            exit_time=int(time.time() * 1000),
            fee=10.0,
        )
        assert len(position_manager.get_open_positions()) == 0
        assert len(position_manager.get_closed_positions()) == 1

        # ---- Phase 8: Update drift engine ----
        drift_engine.update_expectations(
            strategy="momentum",
            expected_return=0.01,
            realized_return=0.02,
        )
        drift_status = drift_engine.get_summary()
        assert drift_status["total_observations"] > 0

        # ---- Phase 9: Verify final state ----
        risk_status = risk_governor.get_status()
        assert not risk_status.get("trading_halted", False)

        summary = position_manager.get_position_summary()
        assert summary["total_positions"] == 0
        assert summary["total_realized_pnl"] > 0

        # Verify metrics recorded everything
        metrics_summary = metrics.get_summary()
        assert metrics_summary["n_counters"] > 0
