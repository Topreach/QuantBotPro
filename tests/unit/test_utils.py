"""
Unit tests for utility modules: config_loader, time_utils, math_utils, decorators.
"""

import time
from typing import Any, Dict

import numpy as np
import pytest

from utils.config_loader import ConfigLoader
from utils.math_utils import (
    sharpe_ratio,
    sortino_ratio,
    calmar_ratio,
    max_drawdown,
    risk_parity_weights,
    entropy,
    kullback_leibler_divergence,
)
from utils.time_utils import (
    to_timestamp,
    from_timestamp,
    align_timestamp,
    get_timeframe_seconds,
    get_trading_session,
)


# =============================================================================
# ConfigLoader Tests
# =============================================================================

class TestConfigLoader:
    """Tests for the ConfigLoader singleton."""

    def test_singleton_pattern(self):
        """ConfigLoader should be a singleton."""
        loader1 = ConfigLoader()
        loader2 = ConfigLoader()
        assert loader1 is loader2

    def test_load_config(self, base_config):
        """Should load and merge configuration."""
        loader = ConfigLoader()
        loader._config = base_config  # Inject test config directly
        assert loader.get("system.name") == "quant-system-test"
        assert loader.get("system.environment") == "test"

    def test_get_nested_key(self, base_config):
        """Should support dot-notation access."""
        loader = ConfigLoader()
        loader._config = base_config
        assert loader.get("data.exchanges") == ["binance"]
        assert loader.get("portfolio.initial_equity") == 100_000.0

    def test_get_default_value(self, base_config):
        """Should return default for missing keys."""
        loader = ConfigLoader()
        loader._config = base_config
        assert loader.get("nonexistent.key", "default") == "default"

    def test_get_nonexistent_key(self, base_config):
        """Should return None for missing keys without default."""
        loader = ConfigLoader()
        loader._config = base_config
        assert loader.get("nonexistent.key") is None

    def test_config_update(self, base_config):
        """Should deep-merge updates."""
        loader = ConfigLoader()
        loader._config = base_config
        from utils.config_loader import deep_merge
        loader._config = deep_merge(loader._config, {"system": {"log_level": "ERROR"}})
        assert loader.get("system.log_level") == "ERROR"
        # Original keys should persist
        assert loader.get("system.name") == "quant-system-test"

    def test_reload(self, base_config):
        """Reload should clear and re-read config."""
        loader = ConfigLoader()
        loader._config = base_config
        loader.reload()
        # After reload, config is read from files, not our injected base_config
        # So system.name should be whatever the actual config files contain
        assert loader.get("system.name") is not None


# =============================================================================
# Math Utils Tests
# =============================================================================

class TestMathUtils:
    """Tests for mathematical utility functions."""

    def test_sharpe_ratio_positive(self):
        """Positive returns should yield positive Sharpe."""
        returns = np.array([0.001] * 100)
        sharpe = sharpe_ratio(returns)
        assert sharpe > 0
        assert isinstance(sharpe, float)

    def test_sharpe_ratio_negative(self):
        """Negative returns should yield negative Sharpe."""
        returns = np.array([-0.001] * 100)
        sharpe = sharpe_ratio(returns)
        assert sharpe < 0

    def test_sharpe_ratio_zero_volatility(self):
        """Zero volatility should return 0."""
        returns = np.array([0.0] * 100)
        sharpe = sharpe_ratio(returns)
        assert sharpe == 0.0

    def test_sharpe_ratio_empty(self):
        """Empty returns should return 0."""
        assert sharpe_ratio(np.array([])) == 0.0

    def test_sortino_ratio_positive(self):
        """Positive returns with some downside should yield positive Sortino."""
        returns = np.array([0.001] * 90 + [-0.005] * 10)
        sortino = sortino_ratio(returns)
        assert sortino > 0

    def test_sortino_ratio_no_downside(self):
        """No downside deviation should return 0 (no risk to measure)."""
        returns = np.array([0.001] * 100)
        sortino = sortino_ratio(returns)
        assert sortino == 0.0

    def test_calmar_ratio(self):
        """Calmar ratio should be return / max drawdown."""
        returns = np.array([0.01, -0.02, 0.03, -0.01, 0.02])
        calmar = calmar_ratio(returns)
        assert isinstance(calmar, float)

    def test_calmar_ratio_no_drawdown(self):
        """No drawdown should return 0."""
        returns = np.array([0.001] * 100)
        assert calmar_ratio(returns) == 0.0

    def test_max_drawdown_simple(self):
        """Simple drawdown calculation."""
        values = np.array([100.0, 110.0, 90.0, 95.0, 85.0, 100.0])
        dd, peak_idx, trough_idx = max_drawdown(values)
        # Peak was 110, trough was 85, so DD = (85-110)/110 = 22.7%
        assert dd == pytest.approx(0.22727, rel=1e-3)

    def test_max_drawdown_no_drawdown(self):
        """Monotonically increasing should have 0 drawdown."""
        values = np.array([100.0, 110.0, 120.0, 130.0])
        dd, _, _ = max_drawdown(values)
        assert dd == 0.0

    def test_max_drawdown_empty(self):
        """Empty values should return 0."""
        dd, _, _ = max_drawdown(np.array([]))
        assert dd == 0.0

    def test_risk_parity_weights(self):
        """Risk parity should equalize risk contribution."""
        cov_matrix = np.array([[1.0, 0.5], [0.5, 1.0]])
        weights = risk_parity_weights(cov_matrix)
        assert len(weights) == 2
        assert sum(weights) == pytest.approx(1.0, rel=1e-3)
        assert all(w > 0 for w in weights)

    def test_risk_parity_weights_single_asset(self):
        """Single asset should return [1.0]."""
        weights = risk_parity_weights(np.array([[1.0]]))
        assert len(weights) == 1
        assert weights[0] == pytest.approx(1.0, rel=1e-3)

    def test_entropy_uniform(self):
        """Uniform distribution should have maximum entropy."""
        probs = np.array([0.25, 0.25, 0.25, 0.25])
        entropy_val = entropy(probs)
        assert entropy_val == pytest.approx(2.0, rel=1e-3)  # log2(4) = 2

    def test_entropy_certain(self):
        """Certain distribution should have zero entropy."""
        probs = np.array([1.0, 0.0, 0.0])
        assert entropy(probs) == 0.0

    def test_entropy_empty(self):
        """Empty probabilities should return 0."""
        assert entropy(np.array([])) == 0.0

    def test_kl_divergence_identical(self):
        """Identical distributions should have zero KL divergence."""
        p = np.array([0.5, 0.5])
        q = np.array([0.5, 0.5])
        assert kullback_leibler_divergence(p, q) == pytest.approx(0.0, abs=1e-6)

    def test_kl_divergence_different(self):
        """Different distributions should have positive KL divergence."""
        p = np.array([0.9, 0.1])
        q = np.array([0.5, 0.5])
        kl = kullback_leibler_divergence(p, q)
        assert kl > 0


# =============================================================================
# Time Utils Tests
# =============================================================================

class TestTimeUtils:
    """Tests for time utility functions."""

    def test_from_timestamp(self):
        """Should convert timestamp to datetime."""
        dt = from_timestamp(1700000000)
        assert dt.year == 2023
        assert dt.month == 11
        assert dt.day == 14

    def test_to_timestamp(self):
        """Should convert datetime to timestamp."""
        from datetime import datetime, timezone
        dt = datetime(2023, 11, 14, 22, 13, 20, tzinfo=timezone.utc)
        ts = to_timestamp(dt)
        assert ts == 1700000000

    def test_roundtrip(self):
        """Datetime -> timestamp -> datetime should preserve value."""
        from datetime import datetime, timezone
        original = datetime(2023, 11, 14, 22, 13, 20, tzinfo=timezone.utc)
        ts = to_timestamp(original)
        dt = from_timestamp(ts)
        assert dt == original

    def test_align_timestamp_1m(self):
        """Should align to 1-minute boundary."""
        ts = 1700000012345  # milliseconds
        aligned = align_timestamp(ts, "1m")
        # 1700000012345 ms = 1700000012.345 s
        # 1700000012.345 / 60 = 28333333.539... -> floor = 28333333
        # 28333333 * 60 = 1699999980 s = 1699999980000 ms
        assert aligned == 1699999980000

    def test_align_timestamp_5m(self):
        """Should align to 5-minute boundary."""
        ts = 1700000123456  # milliseconds
        aligned = align_timestamp(ts, "5m")
        # 1700000123456 ms = 1700000123.456 s
        # 1700000123.456 / 300 = 5666667.078... -> floor = 5666667
        # 5666667 * 300 = 1700000100 s = 1700000100000 ms
        assert aligned == 1700000100000

    def test_get_timeframe_seconds(self):
        """Should convert timeframe strings to seconds."""
        assert get_timeframe_seconds("1m") == 60
        assert get_timeframe_seconds("5m") == 300
        assert get_timeframe_seconds("1h") == 3600
        assert get_timeframe_seconds("1d") == 86400
        assert get_timeframe_seconds("1w") == 604800

    def test_get_timeframe_seconds_invalid(self):
        """Invalid timeframe should raise ValueError."""
        with pytest.raises(ValueError):
            get_timeframe_seconds("invalid")

    def test_get_trading_session(self):
        """Should return a valid trading session string."""
        session = get_trading_session()
        assert session in ("asia", "europe", "americas", "overlap")


# =============================================================================
# Decorator Tests
# =============================================================================

class TestDecorators:
    """Tests for utility decorators."""

    @pytest.mark.asyncio
    async def test_retry_decorator_success(self):
        """Retry should succeed on first attempt."""
        from utils.decorators import retry_on_failure

        call_count = 0

        @retry_on_failure(max_attempts=3, min_wait=0.01, max_wait=0.05)
        async def successful_func():
            nonlocal call_count
            call_count += 1
            return "success"

        result = await successful_func()
        assert result == "success"
        assert call_count == 1

    def test_retry_decorator_failure_then_success(self):
        """Retry should succeed after failures (sync version)."""
        from utils.decorators import retry_on_failure

        call_count = 0

        @retry_on_failure(max_attempts=3, min_wait=0.01, max_wait=0.05)
        def flaky_func():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ValueError("Temporary error")
            return "success"

        result = flaky_func()
        assert result == "success"
        assert call_count == 3

    def test_retry_decorator_exhausted(self):
        """Retry should raise after exhausting attempts (sync version)."""
        from utils.decorators import retry_on_failure

        call_count = 0

        @retry_on_failure(max_attempts=2, min_wait=0.01, max_wait=0.05)
        def always_fails():
            nonlocal call_count
            call_count += 1
            raise ValueError("Persistent error")

        with pytest.raises(ValueError):
            always_fails()
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_timeout_decorator(self):
        """Timeout should raise on slow functions."""
        from utils.decorators import timed

        @timed(timeout_seconds=0.05)
        async def slow_func():
            import asyncio
            await asyncio.sleep(1.0)
            return "done"

        import asyncio
        with pytest.raises((TimeoutError, asyncio.TimeoutError)):
            await slow_func()

    @pytest.mark.asyncio
    async def test_timeout_decorator_success(self):
        """Timeout should not raise on fast functions."""
        from utils.decorators import timed

        @timed(timeout_seconds=1.0)
        async def fast_func():
            return "done"

        result = await fast_func()
        assert result == "done"

    def test_log_execution(self):
        """Log execution decorator should not affect return value."""
        from utils.decorators import log_execution

        @log_execution()
        def simple_func(x: int) -> int:
            return x * 2

        result = simple_func(5)
        assert result == 10
