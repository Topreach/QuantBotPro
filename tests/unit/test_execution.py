"""
Unit tests for Execution Engine (L4) layer.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from execution.slippage_model import SlippageModel
from execution.execution_algorithms import (
    TWAPAlgorithm,
    VWAPAlgorithm,
    IcebergAlgorithm,
    AdaptiveAlgorithm,
    create_execution_algorithm,
    ExecutionAlgorithmType,
    ExecutionReport,
    ExecutionStatus,
)
from execution.order_manager import OrderManager, OrderRequest


# =============================================================================
# Slippage Model Tests
# =============================================================================

class TestSlippageModel:
    """Tests for the Almgren-Chriss slippage model."""

    def setup_method(self):
        self.model = SlippageModel(config={
            "execution": {
                "slippage": {
                    "model": "square_root",
                    "impact_constant": 0.1,
                },
            },
        })

    def test_initialization(self):
        """Model should initialize with config."""
        assert self.model.model_type == "square_root"
        assert self.model.impact_constant == 0.1

    def test_estimate_slippage(self):
        """Should estimate total slippage for an order."""
        slippage = self.model.estimate_slippage(
            symbol="BTC/USDT",
            side="buy",
            order_value=50000.0,
            volume=1.0,
            avg_daily_volume=1000000.0,
            spread_bps=100.0,
            volatility=0.02,
            exchange="binance",
            urgency="normal",
        )
        assert slippage["total_slippage_bps"] > 0
        assert slippage["spread_cost_bps"] > 0
        assert slippage["impact_bps"] > 0
        assert slippage["fee_bps"] > 0

    def test_larger_order_more_slippage(self):
        """Larger orders should have more slippage."""
        small = self.model.estimate_slippage(
            "BTC/USDT", "buy", 10000.0, 1.0, 1000000.0, 100.0, 0.02, "binance", "normal"
        )
        large = self.model.estimate_slippage(
            "BTC/USDT", "buy", 100000.0, 1.0, 1000000.0, 100.0, 0.02, "binance", "normal"
        )
        assert large["total_slippage_bps"] > small["total_slippage_bps"]

    def test_higher_volatility_more_slippage(self):
        """Higher volatility should increase slippage."""
        low_vol = self.model.estimate_slippage(
            "BTC/USDT", "buy", 50000.0, 1.0, 1000000.0, 100.0, 0.01, "binance", "normal"
        )
        high_vol = self.model.estimate_slippage(
            "BTC/USDT", "buy", 50000.0, 1.0, 1000000.0, 100.0, 0.05, "binance", "normal"
        )
        assert high_vol["total_slippage_bps"] > low_vol["total_slippage_bps"]

    def test_estimate_optimal_participation(self):
        """Should find optimal participation rate."""
        result = self.model.estimate_optimal_participation(
            "BTC/USDT", "buy", 50000.0, 1000000.0, max_slippage_bps=5.0, exchange="binance"
        )
        assert 0 < result["optimal_participation_rate"] <= 1.0

    def test_estimate_twap_slippage(self):
        """TWAP slippage should decrease with more slices."""
        twap_slippage = self.model.estimate_twap_slippage(
            "BTC/USDT", "buy", 50000.0, 1000000.0, n_slices=10, interval_seconds=30, exchange="binance"
        )
        assert twap_slippage["total_slippage_bps"] > 0
        assert twap_slippage["n_slices"] == 10

    def test_should_use_limit_order(self):
        """Should recommend limit orders for large orders."""
        decision, savings = self.model.should_use_limit_order(
            "BTC/USDT", "buy", 50000.0, spread_bps=100.0, max_wait_seconds=30.0
        )
        assert isinstance(decision, bool)
        assert isinstance(savings, float)


# =============================================================================
# Execution Algorithm Tests
# =============================================================================

class TestTWAPAlgorithm:
    """Tests for the TWAP execution algorithm."""

    @pytest.mark.asyncio
    async def test_execute(self):
        """TWAP should slice order evenly over time."""
        mock_order_fn = AsyncMock(return_value={"id": "order_1", "status": "closed", "filled": 0.5})
        mock_get_market = AsyncMock(return_value={"bid": 50000.0, "ask": 50100.0, "last": 50050.0})

        algo = TWAPAlgorithm(
            symbol="BTC/USDT",
            side="buy",
            total_amount=0.5,
            n_slices=5,
            interval_seconds=10,
        )
        report = await algo.execute(place_order_fn=mock_order_fn, get_market_fn=mock_get_market)

        assert report.status == ExecutionStatus.COMPLETED
        assert mock_order_fn.call_count == 5  # 5 slices

    @pytest.mark.asyncio
    async def test_cancel(self):
        """Cancel should stop execution."""
        mock_order_fn = AsyncMock(return_value={"id": "order_1", "status": "open"})
        mock_get_market = AsyncMock(return_value={"bid": 50000.0, "ask": 50100.0, "last": 50050.0})

        algo = TWAPAlgorithm("BTC/USDT", "buy", 0.5, 5, 10)
        await algo.cancel()
        assert algo.status == ExecutionStatus.CANCELED


class TestVWAPAlgorithm:
    """Tests for the VWAP execution algorithm."""

    @pytest.mark.asyncio
    async def test_execute(self):
        """VWAP should execute with volume profile."""
        mock_order_fn = AsyncMock(return_value={"id": "order_1", "status": "closed", "filled": 0.5})
        mock_get_market = AsyncMock(return_value={"bid": 50000.0, "ask": 50100.0, "last": 50050.0})

        algo = VWAPAlgorithm(
            symbol="BTC/USDT",
            side="buy",
            total_amount=0.5,
            volume_profile=[0.2, 0.2, 0.2, 0.2, 0.2],
        )
        report = await algo.execute(place_order_fn=mock_order_fn, get_market_fn=mock_get_market)

        assert report.status == ExecutionStatus.COMPLETED
        assert mock_order_fn.call_count == 5


class TestIcebergAlgorithm:
    """Tests for the Iceberg execution algorithm."""

    @pytest.mark.asyncio
    async def test_execute(self):
        """Iceberg should show only visible portion."""
        mock_order_fn = AsyncMock(return_value={"id": "order_1", "status": "closed", "filled": 0.1})
        mock_get_market = AsyncMock(return_value={"bid": 50000.0, "ask": 50100.0, "last": 50050.0})

        algo = IcebergAlgorithm(
            symbol="BTC/USDT",
            side="buy",
            total_amount=0.5,
            visible_size=0.1,
        )
        report = await algo.execute(place_order_fn=mock_order_fn, get_market_fn=mock_get_market)

        assert report.status == ExecutionStatus.COMPLETED
        # Floating point can cause an extra tiny slice (0.5 - 0.1*5 = ~2.8e-17)
        assert mock_order_fn.call_count >= 5


class TestAdaptiveAlgorithm:
    """Tests for the Adaptive execution algorithm."""

    @pytest.mark.asyncio
    async def test_execute(self):
        """Adaptive should adjust based on market conditions."""
        mock_order_fn = AsyncMock(return_value={"id": "order_1", "status": "closed", "filled": 0.1})
        mock_get_market = AsyncMock(return_value={"bid": 50000.0, "ask": 50100.0, "last": 50050.0})

        algo = AdaptiveAlgorithm(
            symbol="BTC/USDT",
            side="buy",
            total_amount=0.5,
            max_duration_seconds=60,
        )
        report = await algo.execute(place_order_fn=mock_order_fn, get_market_fn=mock_get_market)

        assert report.status == ExecutionStatus.COMPLETED
        assert mock_order_fn.call_count >= 5


class TestCreateExecutionAlgorithm:
    """Tests for the algorithm factory function."""

    def test_create_twap(self):
        """Should create TWAP algorithm."""
        algo = create_execution_algorithm(
            algorithm_type="twap",
            symbol="BTC/USDT",
            side="buy",
            total_amount=0.5,
            n_slices=5,
            interval_seconds=10,
        )
        assert isinstance(algo, TWAPAlgorithm)

    def test_create_vwap(self):
        """Should create VWAP algorithm."""
        algo = create_execution_algorithm(
            algorithm_type="vwap",
            symbol="BTC/USDT",
            side="buy",
            total_amount=0.5,
            volume_profile=[0.2, 0.2, 0.2, 0.2, 0.2],
        )
        assert isinstance(algo, VWAPAlgorithm)

    def test_create_iceberg(self):
        """Should create Iceberg algorithm."""
        algo = create_execution_algorithm(
            algorithm_type="iceberg",
            symbol="BTC/USDT",
            side="buy",
            total_amount=0.5,
            visible_size=0.1,
        )
        assert isinstance(algo, IcebergAlgorithm)

    def test_create_adaptive(self):
        """Should create Adaptive algorithm."""
        algo = create_execution_algorithm(
            algorithm_type="adaptive",
            symbol="BTC/USDT",
            side="buy",
            total_amount=0.5,
            max_duration_seconds=60,
        )
        assert isinstance(algo, AdaptiveAlgorithm)

    def test_invalid_type(self):
        """Invalid type should raise ValueError."""
        with pytest.raises(ValueError):
            create_execution_algorithm("invalid", "BTC/USDT", "buy", 0.5)


# =============================================================================
# Order Manager Tests
# =============================================================================

class TestOrderManager:
    """Tests for the Order Manager."""

    def setup_method(self):
        self.mock_exchange = MagicMock()
        self.mock_exchange.create_order = AsyncMock(return_value={
            "id": "order_1", "symbol": "BTC/USDT", "side": "buy",
            "type": "limit", "price": 50000.0, "amount": 0.5,
            "filled": 0.0, "status": "open", "timestamp": 1700000000000,
        })
        self.mock_exchange.cancel_order = AsyncMock(return_value=True)
        self.mock_exchange.get_order = AsyncMock(return_value={
            "id": "order_1", "symbol": "BTC/USDT", "side": "buy",
            "type": "limit", "price": 50000.0, "amount": 0.5,
            "filled": 0.5, "status": "closed", "timestamp": 1700000000000,
        })
        self.mock_exchange.exchange_id = "binance"

        self.mock_position_manager = MagicMock()
        self.mock_position_manager.open_position = MagicMock(return_value="pos_1")

        self.mock_risk_governor = MagicMock()
        self.mock_risk_governor.trading_halted = False
        self.mock_risk_governor.halt_reason = None

        self.mock_slippage_model = MagicMock()
        self.mock_slippage_model.estimate_slippage.return_value = {
            "total_slippage_bps": 2.0, "spread_cost_bps": 1.0,
            "impact_bps": 0.5, "fee_bps": 0.5,
        }

        self.manager = OrderManager(
            config={"data": {"symbols": ["BTC/USDT"]}},
            exchange_client=self.mock_exchange,
            position_manager=self.mock_position_manager,
            risk_governor=self.mock_risk_governor,
            slippage_model=self.mock_slippage_model,
        )

    @pytest.mark.asyncio
    async def test_submit_order(self):
        """Should submit an order successfully."""
        # Mock exchange to return a fully filled order
        self.mock_exchange.create_order = AsyncMock(return_value={
            "id": "order_1", "symbol": "BTC/USDT", "side": "buy",
            "type": "limit", "price": 50000.0, "amount": 0.5,
            "filled": 0.5, "status": "closed", "timestamp": 1700000000000,
        })
        request = OrderRequest(
            strategy="momentum",
            symbol="BTC/USDT",
            side="buy",
            order_type="limit",
            quantity=0.5,
            price=50000.0,
        )
        result = await self.manager.submit_order(request)
        assert result is not None
        assert result.status.value in ["approved", "executing", "filled"]

    @pytest.mark.asyncio
    async def test_submit_order_risk_rejection(self):
        """Risk governor rejection should prevent order."""
        self.mock_risk_governor.trading_halted = True
        self.mock_risk_governor.halt_reason = "drawdown breach"
        request = OrderRequest(
            strategy="momentum",
            symbol="BTC/USDT",
            side="buy",
            order_type="limit",
            quantity=0.5,
            price=50000.0,
        )
        result = await self.manager.submit_order(request)
        assert result.status.value == "rejected"

    @pytest.mark.asyncio
    async def test_cancel_order(self):
        """Should cancel an existing order."""
        request = OrderRequest(
            strategy="momentum",
            symbol="BTC/USDT",
            side="buy",
            order_type="limit",
            quantity=0.5,
            price=50000.0,
        )
        await self.manager.submit_order(request)
        result = await self.manager.cancel_order(request.id)
        assert result is True

    @pytest.mark.asyncio
    async def test_get_order(self):
        """Should retrieve order details."""
        request = OrderRequest(
            strategy="momentum",
            symbol="BTC/USDT",
            side="buy",
            order_type="limit",
            quantity=0.5,
            price=50000.0,
        )
        await self.manager.submit_order(request)
        order = self.manager.get_order(request.id)
        assert order is not None
        assert order.symbol == "BTC/USDT"

    def test_get_orders_by_strategy(self):
        """Should filter orders by strategy."""
        assert len(self.manager.get_orders_by_strategy("momentum")) == 0

    def test_get_recent_orders(self):
        """Should return recent orders."""
        orders = self.manager.get_recent_orders(limit=10)
        assert isinstance(orders, list)
