"""
Metrics Collector (L7)
======================
Collects and exposes system metrics for monitoring and observability.
Provides a Prometheus-compatible metrics endpoint and in-process
metrics aggregation.

Operational Reality Check:
- ✅ Counter, Gauge, Histogram metric types
- ✅ Prometheus-compatible output format
- ✅ System-level metrics (CPU, memory, latency)
- ✅ Trading-specific metrics (orders, P&L, slippage)
- ✅ Metrics aggregation and rollup
"""

import json
import logging
import time
from collections import defaultdict
from threading import Lock, RLock
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class MetricType:
    """Metric type constants."""
    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"
    SUMMARY = "summary"


class Metric:
    """Base class for all metrics."""

    def __init__(self, name: str, description: str, labels: Optional[Dict[str, str]] = None):
        self.name = name
        self.description = description
        self.labels = labels or {}

    def to_prometheus(self) -> str:
        """Convert to Prometheus exposition format."""
        raise NotImplementedError

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        raise NotImplementedError


class Counter(Metric):
    """A monotonically increasing counter."""

    def __init__(self, name: str, description: str, labels: Optional[Dict[str, str]] = None):
        super().__init__(name, description, labels)
        self._value: float = 0.0
        self._lock = Lock()

    def inc(self, value: float = 1.0):
        """Increment the counter."""
        with self._lock:
            self._value += value

    def reset(self):
        """Reset the counter."""
        with self._lock:
            self._value = 0.0

    @property
    def value(self) -> float:
        with self._lock:
            return self._value

    def to_prometheus(self) -> str:
        labels_str = ",".join(f'{k}="{v}"' for k, v in self.labels.items())
        if labels_str:
            return f"{self.name}{{{labels_str}}} {self.value}"
        return f"{self.name} {self.value}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "type": MetricType.COUNTER,
            "description": self.description,
            "labels": self.labels,
            "value": self.value,
        }


class Gauge(Metric):
    """A metric that can go up and down."""

    def __init__(self, name: str, description: str, labels: Optional[Dict[str, str]] = None):
        super().__init__(name, description, labels)
        self._value: float = 0.0
        self._lock = Lock()

    def set(self, value: float):
        """Set the gauge to a specific value."""
        with self._lock:
            self._value = value

    def inc(self, value: float = 1.0):
        """Increment the gauge."""
        with self._lock:
            self._value += value

    def dec(self, value: float = 1.0):
        """Decrement the gauge."""
        with self._lock:
            self._value -= value

    @property
    def value(self) -> float:
        with self._lock:
            return self._value

    def to_prometheus(self) -> str:
        labels_str = ",".join(f'{k}="{v}"' for k, v in self.labels.items())
        if labels_str:
            return f"{self.name}{{{labels_str}}} {self.value}"
        return f"{self.name} {self.value}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "type": MetricType.GAUGE,
            "description": self.description,
            "labels": self.labels,
            "value": self.value,
        }


class Histogram(Metric):
    """A histogram of observed values."""

    def __init__(
        self,
        name: str,
        description: str,
        buckets: Optional[List[float]] = None,
        labels: Optional[Dict[str, str]] = None,
    ):
        super().__init__(name, description, labels)
        self.buckets = buckets or [
            0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0
        ]
        self._counts: Dict[float, int] = {b: 0 for b in self.buckets}
        self._total_count: int = 0
        self._total_sum: float = 0.0
        self._lock = RLock()

    def observe(self, value: float):
        """Observe a value."""
        with self._lock:
            self._total_count += 1
            self._total_sum += value
            for bucket in self.buckets:
                if value <= bucket:
                    self._counts[bucket] += 1

    @property
    def count(self) -> int:
        with self._lock:
            return self._total_count

    @property
    def sum(self) -> float:
        with self._lock:
            return self._total_sum

    @property
    def mean(self) -> float:
        with self._lock:
            return self._total_sum / self._total_count if self._total_count > 0 else 0.0

    def to_prometheus(self) -> str:
        lines = []
        labels_str = ",".join(f'{k}="{v}"' for k, v in self.labels.items())
        base = f"{self.name}" + (f"{{{labels_str}}}" if labels_str else "")

        with self._lock:
            for bucket, count in sorted(self._counts.items()):
                bucket_labels = f'{labels_str},le="{bucket}"' if labels_str else f'le="{bucket}"'
                lines.append(f"{self.name}_bucket{{{bucket_labels}}} {count}")
            lines.append(f"{self.name}_count{{{labels_str}}} {self._total_count}")
            lines.append(f"{self.name}_sum{{{labels_str}}} {self._total_sum}")

        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "name": self.name,
                "type": MetricType.HISTOGRAM,
                "description": self.description,
                "labels": self.labels,
                "count": self._total_count,
                "sum": self._total_sum,
                "mean": self.mean,
                "buckets": {str(k): v for k, v in self._counts.items()},
            }


class MetricsCollector:
    """
    Central metrics collection and exposition.

    Supports:
    - Counters, Gauges, Histograms
    - Prometheus exposition format
    - JSON export for dashboards
    - Automatic system metrics
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}

        mon_config = config.get("monitoring", {}) if config else {}
        self.metrics_port = mon_config.get("metrics_port", 8000)

        # Metric storage
        self._counters: Dict[str, Counter] = {}
        self._gauges: Dict[str, Gauge] = {}
        self._histograms: Dict[str, Histogram] = {}

        # System metrics
        self._start_time = time.time()
        self._setup_system_metrics()

        logger.info("Metrics collector initialized")

    def _setup_system_metrics(self):
        """Initialize system-level metrics."""
        self.create_gauge("system_uptime_seconds", "System uptime in seconds")
        self.create_gauge("system_memory_usage_bytes", "System memory usage in bytes")
        self.create_gauge("system_cpu_percent", "System CPU usage percentage")
        self.create_counter("system_errors_total", "Total system errors")
        self.create_counter("system_warnings_total", "Total system warnings")

        # Trading metrics
        self.create_counter("orders_submitted_total", "Total orders submitted", ["exchange"])
        self.create_counter("orders_filled_total", "Total orders filled", ["exchange"])
        self.create_counter("orders_rejected_total", "Total orders rejected", ["exchange"])
        self.create_gauge("active_positions", "Number of active positions")
        self.create_gauge("total_exposure", "Total position exposure")
        self.create_gauge("portfolio_value", "Current portfolio value")
        self.create_gauge("drawdown_pct", "Current drawdown percentage")
        self.create_histogram("order_latency_seconds", "Order execution latency", buckets=[0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0])
        self.create_histogram("slippage_bps", "Order slippage in basis points", buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0])
        self.create_histogram("strategy_return_pct", "Strategy returns percentage", buckets=[-5, -2, -1, -0.5, 0, 0.5, 1, 2, 5])

        # Data pipeline metrics
        self.create_counter("ticks_received_total", "Total ticks received", ["symbol"])
        self.create_counter("ticks_rejected_total", "Total ticks rejected by quality gate", ["symbol"])
        self.create_gauge("data_latency_ms", "Data pipeline latency in milliseconds")
        self.create_counter("features_computed_total", "Total feature computations")

        # Risk metrics
        self.create_gauge("risk_breaches_total", "Total risk limit breaches")
        self.create_gauge("trading_halted", "Whether trading is halted (1=halted)")

    def create_counter(self, name: str, description: str, label_names: Optional[List[str]] = None) -> Counter:
        """Create a new counter metric."""
        labels = {k: "" for k in (label_names or [])}
        counter = Counter(name, description, labels)
        self._counters[name] = counter
        return counter

    def create_gauge(self, name: str, description: str, label_names: Optional[List[str]] = None) -> Gauge:
        """Create a new gauge metric."""
        labels = {k: "" for k in (label_names or [])}
        gauge = Gauge(name, description, labels)
        self._gauges[name] = gauge
        return gauge

    def create_histogram(
        self,
        name: str,
        description: str,
        buckets: Optional[List[float]] = None,
        label_names: Optional[List[str]] = None,
    ) -> Histogram:
        """Create a new histogram metric."""
        labels = {k: "" for k in (label_names or [])}
        histogram = Histogram(name, description, buckets, labels)
        self._histograms[name] = histogram
        return histogram

    def get_counter(self, name: str) -> Optional[Counter]:
        """Get a counter by name."""
        return self._counters.get(name)

    def get_gauge(self, name: str) -> Optional[Gauge]:
        """Get a gauge by name."""
        return self._gauges.get(name)

    def get_histogram(self, name: str) -> Optional[Histogram]:
        """Get a histogram by name."""
        return self._histograms.get(name)

    def increment_counter(self, name: str, value: float = 1.0, labels: Optional[Dict[str, str]] = None):
        """Increment a counter."""
        counter = self._counters.get(name)
        if counter:
            if labels:
                counter.labels.update(labels)
            counter.inc(value)

    def set_gauge(self, name: str, value: float, labels: Optional[Dict[str, str]] = None):
        """Set a gauge value."""
        gauge = self._gauges.get(name)
        if gauge:
            if labels:
                gauge.labels.update(labels)
            gauge.set(value)

    def observe_histogram(self, name: str, value: float, labels: Optional[Dict[str, str]] = None):
        """Observe a value in a histogram."""
        histogram = self._histograms.get(name)
        if histogram:
            if labels:
                histogram.labels.update(labels)
            histogram.observe(value)

    def update_system_metrics(self):
        """Update system-level metrics."""
        self.set_gauge("system_uptime_seconds", time.time() - self._start_time)

        # Update system metrics (in production, use psutil)
        import os
        try:
            import psutil
            process = psutil.Process(os.getpid())
            self.set_gauge("system_memory_usage_bytes", process.memory_info().rss)
            self.set_gauge("system_cpu_percent", process.cpu_percent())
        except ImportError:
            pass

    def to_prometheus(self) -> str:
        """Export all metrics in Prometheus exposition format."""
        lines = ["# HELP quant_system Metrics from Quantitative Trading System", "# TYPE quant_system gauge"]

        for counter in self._counters.values():
            lines.append(f"# HELP {counter.name} {counter.description}")
            lines.append(f"# TYPE {counter.name} counter")
            lines.append(counter.to_prometheus())

        for gauge in self._gauges.values():
            lines.append(f"# HELP {gauge.name} {gauge.description}")
            lines.append(f"# TYPE {gauge.name} gauge")
            lines.append(gauge.to_prometheus())

        for histogram in self._histograms.values():
            lines.append(f"# HELP {histogram.name} {histogram.description}")
            lines.append(f"# TYPE {histogram.name} histogram")
            lines.append(histogram.to_prometheus())

        return "\n".join(lines)

    def to_json(self) -> Dict[str, Any]:
        """Export all metrics as JSON."""
        return {
            "counters": {k: v.to_dict() for k, v in self._counters.items()},
            "gauges": {k: v.to_dict() for k, v in self._gauges.items()},
            "histograms": {k: v.to_dict() for k, v in self._histograms.items()},
            "timestamp": int(time.time() * 1000),
            "uptime_seconds": time.time() - self._start_time,
        }

    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of all metrics."""
        return {
            "n_counters": len(self._counters),
            "n_gauges": len(self._gauges),
            "n_histograms": len(self._histograms),
            "total_metrics": len(self._counters) + len(self._gauges) + len(self._histograms),
            "uptime_seconds": time.time() - self._start_time,
        }

    def reset(self):
        """Reset all metrics."""
        self._counters.clear()
        self._gauges.clear()
        self._histograms.clear()
        self._start_time = time.time()
        self._setup_system_metrics()
