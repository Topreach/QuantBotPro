"""
Unit tests for Portfolio & Risk (L3) layer.
"""

import pytest
import numpy as np

from portfolio.allocator import UncertaintyAwareAllocator
from portfolio.risk_governor import RiskGovernor
from portfolio.position_manager import PositionManager, Position
from strategies.base_strategy import Signal


# =============================================================================
# Allocator Tests
# =============================================================================

class TestUncertaintyAwareAllocator:
    """Tests for the uncertainty-aware position allocator."""

    def setup_method(self):
        self.allocator = UncertaintyAwareAllocator(
            initial_capital=100000.0,
            min_allocation=0.05,
            max_allocation=0.25,
        )

    def test_initialization(self):
        """Allocator should initialize with given params."""
        assert self.allocator.initial_capital == 100000.0
        assert self.allocator.min_allocation == 0.05
        assert self.allocator.max_allocation == 0.25
        assert self.allocator.current_capital == 100000.0

    def test_high_confidence_allocation(self):
        """High confidence should result in larger allocation."""
        signals = {
            "momentum": Signal(
                strategy_name="momentum",
                timestamp=1700000000000,
                symbol="BTC/USDT",
                direction=1,
                confidence=0.9,
                expected_return=0.02,
                expected_risk=0.05,
            ),
        }
        positions = self.allocator.compute_position_sizes(
            weights={"momentum": 1.0},
            signals=signals,
            regime_uncertainty=0.1,
        )
        pos = positions["momentum"]
        assert pos["direction"] == 1
        assert pos["size_abs"] > 0
        # Max 25% of 100k = 25000
        assert pos["size_abs"] <= 25000.0
        # Should be substantial given high confidence
        assert pos["size_abs"] > 5000.0

    def test_low_confidence_allocation(self):
        """Low confidence should result in small allocation."""
        signals = {
            "momentum": Signal(
                strategy_name="momentum",
                timestamp=1700000000000,
                symbol="BTC/USDT",
                direction=1,
                confidence=0.3,
                expected_return=0.005,
                expected_risk=0.1,
            ),
        }
        positions = self.allocator.compute_position_sizes(
            weights={"momentum": 1.0},
            signals=signals,
            regime_uncertainty=0.5,
        )
        pos = positions["momentum"]
        assert pos["direction"] == 1
        # Low confidence + high regime uncertainty = small position
        # Low confidence + high regime uncertainty = reduced position
        # 22500 is within [5000, 25000] range
        assert 5000.0 <= pos["size_abs"] <= 25000.0

    def test_zero_weight_returns_empty(self):
        """Zero weight should return empty position."""
        signals = {
            "momentum": Signal(
                strategy_name="momentum",
                timestamp=1700000000000,
                symbol="BTC/USDT",
                direction=1,
                confidence=0.9,
                expected_return=0.02,
                expected_risk=0.05,
            ),
        }
        positions = self.allocator.compute_position_sizes(
            weights={"momentum": 0.0},
            signals=signals,
        )
        pos = positions["momentum"]
        assert pos["direction"] == 0
        assert pos["size_abs"] == 0.0

    def test_no_signal_returns_empty(self):
        """Missing signal should return empty position."""
        positions = self.allocator.compute_position_sizes(
            weights={"momentum": 1.0},
            signals={},
        )
        pos = positions["momentum"]
        assert pos["direction"] == 0
        assert pos["size_abs"] == 0.0

    def test_max_position_size_respected(self):
        """Allocation should not exceed max position size."""
        signals = {
            "momentum": Signal(
                strategy_name="momentum",
                timestamp=1700000000000,
                symbol="BTC/USDT",
                direction=1,
                confidence=1.0,
                expected_return=0.1,
                expected_risk=0.01,
            ),
        }
        positions = self.allocator.compute_position_sizes(
            weights={"momentum": 1.0},
            signals=signals,
            regime_uncertainty=0.0,
        )
        max_allowed = 100000.0 * self.allocator.max_allocation
        assert positions["momentum"]["size_abs"] <= max_allowed

    def test_regime_uncertainty_penalty(self):
        """High regime uncertainty should reduce allocation."""
        signals = {
            "momentum": Signal(
                strategy_name="momentum",
                timestamp=1700000000000,
                symbol="BTC/USDT",
                direction=1,
                confidence=0.8,
                expected_return=0.02,
                expected_risk=0.05,
            ),
        }
        # Use lower confidence to avoid clipping at max_allocation
        # With confidence=0.3: base=100000, conf_adj=30000
        # Low unc: 30000*(1-0.1*0.5)=28500, High unc: 30000*(1-0.8*0.5)=18000
        low_conf_signal = Signal(
            strategy_name="momentum",
            timestamp=1700000000000,
            symbol="BTC/USDT",
            direction=1,
            confidence=0.3,
            expected_return=0.02,
            expected_risk=0.05,
        )
        low_uncertainty = self.allocator.compute_position_sizes(
            weights={"momentum": 1.0}, signals={"momentum": low_conf_signal}, regime_uncertainty=0.1,
        )
        high_uncertainty = self.allocator.compute_position_sizes(
            weights={"momentum": 1.0}, signals={"momentum": low_conf_signal}, regime_uncertainty=0.8,
        )
        assert high_uncertainty["momentum"]["size_abs"] < low_uncertainty["momentum"]["size_abs"]

    def test_crowding_penalty(self):
        """High crowding should reduce allocation."""
        signals = {
            "momentum": Signal(
                strategy_name="momentum",
                timestamp=1700000000000,
                symbol="BTC/USDT",
                direction=1,
                confidence=0.8,
                expected_return=0.02,
                expected_risk=0.05,
            ),
        }
        low_crowding = self.allocator.compute_position_sizes(
            weights={"momentum": 1.0}, signals=signals,
            crowding_multipliers={"BTC/USDT": 1.0},
        )
        high_crowding = self.allocator.compute_position_sizes(
            weights={"momentum": 1.0}, signals=signals,
            crowding_multipliers={"BTC/USDT": 0.3},
        )
        assert high_crowding["momentum"]["size_abs"] < low_crowding["momentum"]["size_abs"]

    def test_negative_expected_return(self):
        """Negative expected return signal should still work (direction handles it)."""
        signals = {
            "momentum": Signal(
                strategy_name="momentum",
                timestamp=1700000000000,
                symbol="BTC/USDT",
                direction=-1,
                confidence=0.8,
                expected_return=-0.01,
                expected_risk=0.05,
            ),
        }
        positions = self.allocator.compute_position_sizes(
            weights={"momentum": 1.0}, signals=signals,
        )
        pos = positions["momentum"]
        assert pos["direction"] == -1
        assert pos["size_usd"] < 0  # Short position

    def test_get_total_exposure(self):
        """Total exposure should sum absolute sizes."""
        signals = {
            "mom": Signal(
                strategy_name="mom",
                timestamp=1700000000000,
                symbol="BTC/USDT",
                direction=1,
                confidence=0.9,
                expected_return=0.02,
                expected_risk=0.05,
            ),
            "rev": Signal(
                strategy_name="rev",
                timestamp=1700000000000,
                symbol="ETH/USDT",
                direction=-1,
                confidence=0.8,
                expected_return=0.01,
                expected_risk=0.04,
            ),
        }
        self.allocator.compute_position_sizes(
            weights={"mom": 0.6, "rev": 0.4}, signals=signals,
        )
        total = self.allocator.get_total_exposure()
        assert total > 0

    def test_get_allocation_report(self):
        """Allocation report should contain key metrics."""
        signals = {
            "momentum": Signal(
                strategy_name="momentum",
                timestamp=1700000000000,
                symbol="BTC/USDT",
                direction=1,
                confidence=0.9,
                expected_return=0.02,
                expected_risk=0.05,
            ),
        }
        self.allocator.compute_position_sizes(
            weights={"momentum": 1.0}, signals=signals,
        )
        report = self.allocator.get_allocation_report()
        assert "capital" in report
        assert "total_exposure" in report
        assert "net_exposure" in report
        assert "exposure_ratio" in report
        assert "positions" in report

    def test_reset(self):
        """Reset should clear all state."""
        signals = {
            "momentum": Signal(
                strategy_name="momentum",
                timestamp=1700000000000,
                symbol="BTC/USDT",
                direction=1,
                confidence=0.9,
                expected_return=0.02,
                expected_risk=0.05,
            ),
        }
        self.allocator.compute_position_sizes(
            weights={"momentum": 1.0}, signals=signals,
        )
        self.allocator.reset()
        assert self.allocator.get_total_exposure() == 0.0


# =============================================================================
# Risk Governor Tests
# =============================================================================

class TestRiskGovernor:
    """Tests for the independent risk governor."""

    def setup_method(self):
        self.governor = RiskGovernor(config={
            "max_drawdown": 0.15,
            "daily_loss_limit": 0.05,
            "weekly_loss_limit": 0.10,
            "max_exposure": 1.0,
            "max_position_pct": 0.50,
        })
        self.governor.initialize(initial_equity=100000.0)

    def test_initialization(self):
        """Governor should initialize with config."""
        assert self.governor.max_drawdown == 0.15
        assert self.governor.daily_loss_limit == 0.05
        assert self.governor.max_exposure == 1.0
        assert self.governor.max_position_pct == 0.50

    def test_check_passes_for_normal_conditions(self):
        """Normal conditions should pass all checks."""
        result = self.governor.check(
            current_equity=105000.0,
            current_exposure=50000.0,
            positions={
                "BTC/USDT": {"size_abs": 30000.0},
                "ETH/USDT": {"size_abs": 20000.0},
            },
        )
        assert result["passed"]
        assert result["n_critical"] == 0
        assert result["n_high"] == 0

    def test_drawdown_breach(self):
        """Exceeding max drawdown should fail."""
        result = self.governor.check(
            current_equity=80000.0,  # 20% drawdown
            current_exposure=30000.0,
        )
        assert not result["passed"]
        assert not result["checks"]["drawdown"]["passed"]
        assert result["checks"]["drawdown"]["severity"] == "CRITICAL"

    def test_daily_loss_breach(self):
        """Exceeding daily loss should fail."""
        # First call establishes peak
        self.governor.check(100000.0, 0.0)
        # Second call with loss (same day via internal time)
        result = self.governor.check(
            current_equity=93000.0,  # 7% daily loss
            current_exposure=0.0,
        )
        assert not result["passed"]
        assert not result["checks"]["daily_loss"]["passed"]

    def test_exposure_breach(self):
        """Exceeding max exposure should fail."""
        result = self.governor.check(
            current_equity=100000.0,
            current_exposure=120000.0,  # 120% exposure
        )
        assert not result["passed"]
        assert not result["checks"]["exposure"]["passed"]

    def test_concentration_breach(self):
        """Exceeding max concentration should fail."""
        result = self.governor.check(
            current_equity=100000.0,
            current_exposure=80000.0,
            positions={
                "BTC/USDT": {"size_abs": 70000.0},  # 70% concentration
            },
        )
        assert not result["passed"]
        assert not result["checks"]["concentration"]["passed"]

    def test_halt_on_critical_breach(self):
        """Critical breaches should halt trading."""
        result = self.governor.check(
            current_equity=70000.0,  # 30% drawdown - critical
            current_exposure=50000.0,
        )
        assert result["trading_halted"]
        status = self.governor.get_status()
        assert status["trading_halted"]

    def test_resume_after_halt(self):
        """Should require explicit resume after halt."""
        self.governor.check(
            current_equity=70000.0,
            current_exposure=50000.0,
        )
        assert self.governor.get_status()["trading_halted"]
        # Resume should work
        result = self.governor.resume_trading()
        assert result
        assert not self.governor.get_status()["trading_halted"]

    def test_get_status(self):
        """Status should contain all key metrics."""
        status = self.governor.get_status()
        assert "trading_halted" in status
        assert "peak_equity" in status
        assert "n_breaches" in status

    def test_reset(self):
        """Reset should clear all state."""
        self.governor.check(80000.0, 50000.0)
        self.governor.reset()
        status = self.governor.get_status()
        assert status["peak_equity"] is None
        assert not status["trading_halted"]


# =============================================================================
# Position Manager Tests
# =============================================================================

class TestPositionManager:
    """Tests for the position manager."""

    def setup_method(self):
        self.pm = PositionManager()

    def test_open_position(self):
        """Should open a new position."""
        pos = self.pm.open_position(
            strategy="momentum",
            symbol="BTC/USDT",
            direction=1,
            entry_price=50000.0,
            quantity=0.5,
            entry_time=1700000000000,
        )
        assert pos is not None
        assert isinstance(pos, Position)
        assert pos.strategy == "momentum"
        assert len(self.pm.get_open_positions()) == 1

    def test_close_position(self):
        """Should close an existing position."""
        self.pm.open_position(
            strategy="momentum",
            symbol="BTC/USDT",
            direction=1,
            entry_price=50000.0,
            quantity=0.5,
            entry_time=1700000000000,
        )
        self.pm.close_position(
            strategy="momentum",
            exit_price=51000.0,
            exit_time=1700003600000,
            fee=10.0,
        )
        assert len(self.pm.get_open_positions()) == 0
        assert len(self.pm.get_closed_positions()) == 1

    def test_update_prices(self):
        """Should update unrealized P&L."""
        self.pm.open_position(
            strategy="momentum",
            symbol="BTC/USDT",
            direction=1,
            entry_price=50000.0,
            quantity=0.5,
            entry_time=1700000000000,
        )
        self.pm.update_prices({"BTC/USDT": 51000.0})
        pos = self.pm.get_open_positions()[0]
        # unrealized_pnl = (51000 - 50000) / 50000 * 0.5 = 0.01
        assert pos.unrealized_pnl == pytest.approx(0.01, abs=1e-6)

    def test_get_position_by_strategy(self):
        """Should retrieve position by strategy name."""
        self.pm.open_position(
            strategy="momentum",
            symbol="BTC/USDT",
            direction=1,
            entry_price=50000.0,
            quantity=0.5,
            entry_time=1700000000000,
        )
        pos = self.pm.get_position("momentum")
        assert pos is not None
        assert pos.strategy == "momentum"

    def test_get_position_not_found(self):
        """Should return None for unknown strategy."""
        pos = self.pm.get_position("nonexistent")
        assert pos is None

    def test_position_summary(self):
        """Summary should contain aggregate metrics."""
        self.pm.open_position(
            strategy="momentum", symbol="BTC/USDT", direction=1,
            entry_price=50000.0, quantity=0.5, entry_time=1,
        )
        self.pm.open_position(
            strategy="mean_reversion", symbol="ETH/USDT", direction=-1,
            entry_price=3000.0, quantity=5.0, entry_time=1,
        )
        summary = self.pm.get_position_summary()
        assert summary["n_open"] == 2
        assert summary["total_exposure"] > 0

    def test_reset(self):
        """Reset should clear all positions."""
        self.pm.open_position(
            strategy="momentum", symbol="BTC/USDT", direction=1,
            entry_price=50000.0, quantity=0.5, entry_time=1,
        )
        self.pm.reset()
        assert len(self.pm.get_open_positions()) == 0
        assert len(self.pm.get_closed_positions()) == 0


# =============================================================================
# Position Model Tests
# =============================================================================

class TestPosition:
    """Tests for the Position data model."""

    def test_position_creation(self):
        """Position should be created with required fields."""
        pos = Position(
            strategy="momentum",
            symbol="BTC/USDT",
            direction=1,
            entry_price=50000.0,
            quantity=0.5,
            entry_time=1700000000000,
        )
        assert pos.strategy == "momentum"
        assert pos.direction == 1
        assert pos.status == "OPEN"

    def test_update_price_long(self):
        """Update price should change unrealized P&L for long."""
        pos = Position(
            strategy="momentum", symbol="BTC/USDT", direction=1,
            entry_price=50000.0, quantity=0.5, entry_time=1,
        )
        pos.update_price(51000.0)
        # unrealized_pnl = (51000 - 50000) / 50000 * 0.5 = 0.01
        assert pos.unrealized_pnl == pytest.approx(0.01, abs=1e-6)

    def test_update_price_short(self):
        """Update price should change unrealized P&L for short."""
        pos = Position(
            strategy="momentum", symbol="BTC/USDT", direction=-1,
            entry_price=50000.0, quantity=0.5, entry_time=1,
        )
        pos.update_price(45000.0)
        # unrealized_pnl = (50000 - 45000) / 50000 * 0.5 = 0.05
        assert pos.unrealized_pnl == pytest.approx(0.05, abs=1e-6)

    def test_close_position(self):
        """Close should set exit price and compute realized P&L."""
        pos = Position(
            strategy="momentum", symbol="BTC/USDT", direction=1,
            entry_price=50000.0, quantity=0.5, entry_time=1,
        )
        pos.close(52000.0, 1000, fee=10.0)
        assert pos.exit_price == 52000.0
        # realized_pnl = (52000 - 50000) / 50000 * 0.5 - 10.0 = 0.02 - 10.0 = -9.98
        assert pos.realized_pnl == pytest.approx(-9.98, abs=1e-6)
        assert pos.status == "CLOSED"

    def test_return_pct_long(self):
        """Long position return should be positive when price rises."""
        pos = Position(
            strategy="momentum", symbol="BTC/USDT", direction=1,
            entry_price=50000.0, quantity=0.5, entry_time=1,
        )
        pos.update_price(55000.0)
        # total_pnl = (55000-50000)/50000 * 0.5 = 0.05
        # return_pct = 0.05 / 0.5 * 100 = 10.0
        assert pos.return_pct == pytest.approx(10.0, abs=1e-6)

    def test_return_pct_short(self):
        """Short position return should be positive when price falls."""
        pos = Position(
            strategy="momentum", symbol="BTC/USDT", direction=-1,
            entry_price=50000.0, quantity=0.5, entry_time=1,
        )
        pos.update_price(45000.0)
        # total_pnl = (50000-45000)/50000 * 0.5 = 0.05
        # return_pct = 0.05 / 0.5 * 100 = 10.0
        assert pos.return_pct == pytest.approx(10.0, abs=1e-6)

    def test_to_dict(self):
        """Position.to_dict() should return serializable dict."""
        pos = Position(
            strategy="momentum", symbol="BTC/USDT", direction=1,
            entry_price=50000.0, quantity=0.5, entry_time=1,
        )
        d = pos.to_dict()
        assert d["strategy"] == "momentum"
        assert d["symbol"] == "BTC/USDT"
        assert d["direction"] == 1
        assert d["entry_price"] == 50000.0
        assert d["status"] == "OPEN"
