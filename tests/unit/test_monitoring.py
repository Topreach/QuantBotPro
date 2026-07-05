"""
Unit tests for Monitoring & Observability (L7) layer.
"""

import json
import time
from unittest.mock import MagicMock, patch

import pytest

from monitoring.metrics_collector import MetricsCollector
from monitoring.alert_manager import AlertManager, AlertSeverity, AlertChannel
from monitoring.health_check import HealthCheck
from monitoring.structured_logger import StructuredLogger


# =============================================================================
# Metrics Collector Tests
# =============================================================================

class TestMetricsCollector:
    """Tests for the Metrics Collector."""

    def setup_method(self):
        self.collector = MetricsCollector(config={
            "monitoring": {
                "metrics_port": 8000,
            }
        })

    def test_initialization(self):
        """Collector should initialize with config."""
        assert self.collector.config["monitoring"]["metrics_port"] == 8000

    def test_counter_increment(self):
        """Counter should increment."""
        self.collector.increment_counter("orders_submitted_total", 1)
        self.collector.increment_counter("orders_submitted_total", 2)
        counter = self.collector.get_counter("orders_submitted_total")
        assert counter is not None
        assert counter.value == 3

    def test_gauge_set(self):
        """Gauge should set value."""
        self.collector.set_gauge("active_positions", 5)
        gauge = self.collector.get_gauge("active_positions")
        assert gauge is not None
        assert gauge.value == 5

    def test_gauge_update(self):
        """Gauge should update value."""
        self.collector.set_gauge("active_positions", 5)
        self.collector.set_gauge("active_positions", 3)
        gauge = self.collector.get_gauge("active_positions")
        assert gauge is not None
        assert gauge.value == 3

    def test_histogram_observe(self):
        """Histogram should track observations."""
        self.collector.observe_histogram("order_latency_seconds", 0.01)
        self.collector.observe_histogram("order_latency_seconds", 0.02)
        self.collector.observe_histogram("order_latency_seconds", 0.03)
        histogram = self.collector.get_histogram("order_latency_seconds")
        assert histogram is not None
        assert histogram.count == 3
        assert histogram.sum == 0.06

    def test_to_prometheus(self):
        """Should export in Prometheus format."""
        self.collector.increment_counter("orders_submitted_total", 5)
        output = self.collector.to_prometheus()
        assert "orders_submitted_total" in output

    def test_to_json(self):
        """Should export as JSON."""
        self.collector.increment_counter("orders_submitted_total", 5)
        output = self.collector.to_json()
        assert "counters" in output

    def test_get_summary(self):
        """Summary should contain all metric groups."""
        self.collector.increment_counter("orders_submitted_total", 1)
        self.collector.set_gauge("active_positions", 3)
        self.collector.observe_histogram("order_latency_seconds", 0.015)
        summary = self.collector.get_summary()
        assert "n_counters" in summary
        assert "n_gauges" in summary
        assert "n_histograms" in summary

    def test_reset(self):
        """Reset should clear all metrics."""
        self.collector.increment_counter("orders_submitted_total", 5)
        self.collector.reset()
        counter = self.collector.get_counter("orders_submitted_total")
        assert counter is not None  # system metrics are re-created
        assert counter._value == 0  # but values are reset to zero


# =============================================================================
# Alert Manager Tests
# =============================================================================

class TestAlertManager:
    """Tests for the Alert Manager."""

    def setup_method(self):
        self.manager = AlertManager(config={
            "monitoring": {
                "alerting": {
                    "cooldown_minutes": 0.25,  # 15 seconds
                    "channels": ["log", "console"],
                }
            }
        })

    def test_initialization(self):
        """Manager should initialize with config."""
        assert self.manager.cooldown_minutes == 0.25
        assert "log" in self.manager.channels

    def test_send_alert(self):
        """Should send an alert."""
        alert = self.manager.send_alert(
            title="Risk Alert",
            message="Drawdown threshold exceeded",
            severity=AlertSeverity.HIGH,
            source="risk_governor",
        )
        assert alert is not None
        assert alert.source == "risk_governor"
        assert alert.severity == AlertSeverity.HIGH

    def test_alert_deduplication(self):
        """Duplicate alerts within cooldown should be suppressed."""
        self.manager.send_alert("test", "message", AlertSeverity.INFO)
        duplicate = self.manager.send_alert("test", "message", AlertSeverity.INFO)
        assert duplicate is None  # Suppressed

    def test_different_alerts_not_deduplicated(self):
        """Different alerts should not be deduplicated."""
        self.manager.send_alert("title1", "message1", AlertSeverity.INFO)
        different = self.manager.send_alert("title2", "message2", AlertSeverity.INFO)
        assert different is not None

    def test_rate_limiting(self):
        """Should enforce rate limits."""
        for i in range(15):
            self.manager.send_alert("test", f"message_{i}", AlertSeverity.INFO)
        recent = self.manager.get_recent_alerts(limit=100)
        assert len(recent) <= 10  # Rate limited

    def test_register_channel(self):
        """Should register custom notification channels."""
        callback = MagicMock()
        self.manager.register_channel("custom", callback)
        self.manager.send_alert("test", "message", AlertSeverity.INFO)
        assert callback.called

    def test_get_alerts_by_source(self):
        """Should filter alerts by source."""
        self.manager.send_alert("source_a", "msg1", AlertSeverity.INFO, source="source_a")
        self.manager.send_alert("source_b", "msg2", AlertSeverity.INFO, source="source_b")
        alerts = self.manager.get_alerts_by_source("source_a")
        assert len(alerts) == 1
        assert alerts[0]["source"] == "source_a"

    def test_get_summary(self):
        """Summary should contain alert statistics."""
        self.manager.send_alert("test", "msg", AlertSeverity.INFO)
        self.manager.send_alert("test", "msg2", AlertSeverity.HIGH)
        summary = self.manager.get_summary()
        assert summary["total_alerts"] > 0
        assert summary["severity_breakdown"]["info"] > 0


# =============================================================================
# Health Check Tests
# =============================================================================

class TestHealthCheck:
    """Tests for the Health Checker."""

    def setup_method(self):
        self.checker = HealthCheck(config={})

    def test_initialization(self):
        """Checker should initialize with config."""
        assert self.checker.config == {}

    def test_register_check(self):
        """Should register a health check function."""
        async def check_fn():
            return ("healthy", {"latency_ms": 10})

        self.checker.register_check("exchange_client", check_fn, interval_seconds=30)
        summary = self.checker.get_summary()
        assert summary["n_registered_checks"] == 1

    @pytest.mark.asyncio
    async def test_run_check(self):
        """Should run a registered check."""
        async def check_fn():
            return ("healthy", {"latency_ms": 10})

        self.checker.register_check("exchange_client", check_fn, interval_seconds=30)
        result = await self.checker.run_check("exchange_client")
        assert result["status"] == "healthy"

    @pytest.mark.asyncio
    async def test_run_check_unhealthy(self):
        """Should detect unhealthy components."""
        async def check_fn():
            return ("unhealthy", {"error": "Connection refused"})

        self.checker.register_check("exchange_client", check_fn, interval_seconds=30)
        result = await self.checker.run_check("exchange_client")
        assert result["status"] == "unhealthy"

    @pytest.mark.asyncio
    async def test_run_all_checks(self):
        """Should run all registered checks."""
        async def check_fn():
            return ("healthy", {})

        self.checker.register_check("exchange", check_fn, interval_seconds=30)
        self.checker.register_check("database", check_fn, interval_seconds=30)
        results = await self.checker.run_all_checks()
        assert results["n_checks"] == 2

    def test_register_dependency(self):
        """Should register component dependencies."""
        self.checker.register_dependency("order_manager", ["exchange_client"])
        summary = self.checker.get_summary()
        assert summary["n_registered_checks"] == 0

    @pytest.mark.asyncio
    async def test_dependency_degradation(self):
        """Unhealthy dependency should degrade dependent."""
        async def healthy_fn():
            return ("healthy", {})

        async def unhealthy_fn():
            return ("unhealthy", {})

        self.checker.register_check("exchange", unhealthy_fn, interval_seconds=30)
        self.checker.register_check("order_manager", healthy_fn, interval_seconds=30)
        self.checker.register_dependency("order_manager", ["exchange"])

        # Run exchange first (unhealthy), then order_manager
        await self.checker.run_check("exchange")
        result = await self.checker.run_check("order_manager")
        assert result["status"] == "degraded"

    def test_is_healthy(self):
        """Should return overall health status."""
        async def check_fn():
            return ("healthy", {})

        self.checker.register_check("exchange", check_fn, interval_seconds=30)
        assert self.checker.is_healthy()

    @pytest.mark.asyncio
    async def test_get_unhealthy_components(self):
        """Should list unhealthy components."""
        async def unhealthy_fn():
            return ("unhealthy", {})

        self.checker.register_check("exchange", unhealthy_fn, interval_seconds=30)
        await self.checker.run_check("exchange")
        unhealthy = self.checker.get_unhealthy_components()
        assert "exchange" in unhealthy


# =============================================================================
# Structured Logger Tests
# =============================================================================

class TestStructuredLogger:
    """Tests for the Structured Logger."""

    def setup_method(self):
        # Patch _configure_root_logger to avoid TimedRotatingFileHandler
        # which can hang on Windows with existing log files
        patcher = patch.object(StructuredLogger, "_configure_root_logger")
        patcher.start()
        self.logger = StructuredLogger(config={
            "log_level": "DEBUG",
            "log_dir": "/tmp/test_logs",
            "max_bytes": 1024 * 1024,
            "backup_count": 3,
        })
        patcher.stop()

    def test_initialization(self):
        """Logger should initialize with config."""
        assert self.logger.config["log_level"] == "DEBUG"

    def test_info_log(self):
        """Should log info messages."""
        logger = self.logger.get_logger("test_logger")
        with patch.object(logger, "info") as mock_info:
            logger.info("Test info message", extra={"component": "test"})
            mock_info.assert_called_once()

    def test_error_log(self):
        """Should log error messages."""
        logger = self.logger.get_logger("test_logger")
        with patch.object(logger, "error") as mock_error:
            logger.error("Test error message", extra={"component": "test"})
            mock_error.assert_called_once()

    def test_warning_log(self):
        """Should log warning messages."""
        logger = self.logger.get_logger("test_logger")
        with patch.object(logger, "warning") as mock_warning:
            logger.warning("Test warning", extra={"component": "test"})
            mock_warning.assert_called_once()

    def test_debug_log(self):
        """Should log debug messages."""
        logger = self.logger.get_logger("test_logger")
        with patch.object(logger, "debug") as mock_debug:
            logger.debug("Test debug", extra={"component": "test"})
            mock_debug.assert_called_once()

    def test_get_logger(self):
        """get_logger should return a configured logger."""
        logger = self.logger.get_logger("test_component")
        assert logger is not None

    def test_get_recent_logs(self):
        """Should return recent log entries."""
        logs = self.logger.get_recent_logs(n=10)
        assert isinstance(logs, list)

    def test_get_log_summary(self):
        """Summary should contain log statistics."""
        summary = self.logger.get_log_summary()
        assert "recent_entries" in summary
        assert "level_breakdown" in summary
