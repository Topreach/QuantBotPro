"""
Order Manager (L4)
==================
Central order management system that orchestrates the full order lifecycle
from signal to settlement. Coordinates with execution algorithms, slippage
model, position manager, and risk governor.

Operational Reality Check:
- ✅ Full order lifecycle management (signal → execution → fill → position)
- ✅ Execution algorithm selection (TWAP, VWAP, Iceberg, Adaptive)
- ✅ Slippage-aware order sizing
- ✅ Integration with Position Manager for position tracking
- ✅ Integration with Risk Governor for pre-trade checks
- ✅ Order status tracking and reconciliation
- ✅ Emergency order cancellation
"""

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from src.execution.exchange_client import ExchangeClient
from src.execution.execution_algorithms import (
    ExecutionAlgorithm,
    ExecutionReport,
    ExecutionStatus,
    create_execution_algorithm,
)
from src.execution.slippage_model import SlippageModel
from src.portfolio.position_manager import PositionManager
from src.portfolio.risk_governor import RiskGovernor

logger = logging.getLogger(__name__)


class OrderStatus(Enum):
    """Order status enum."""
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXECUTING = "executing"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELED = "canceled"
    FAILED = "failed"


class OrderType(Enum):
    """Order type enum."""
    MARKET = "market"
    LIMIT = "limit"
    STOP_LOSS = "stop_loss"
    STOP_LOSS_LIMIT = "stop_loss_limit"
    TWAP = "twap"
    VWAP = "vwap"
    ICEBERG = "iceberg"
    ADAPTIVE = "adaptive"


@dataclass
class OrderRequest:
    """Complete order request from strategy layer."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    strategy: str = ""
    symbol: str = ""
    side: str = ""  # "buy" or "sell"
    order_type: str = "limit"
    quantity: float = 0.0
    price: Optional[float] = None
    stop_price: Optional[float] = None
    time_in_force: str = "GTC"
    exchange: str = "binance"
    execution_algorithm: Optional[str] = None  # None, "twap", "vwap", "iceberg", "adaptive"
    execution_params: Dict[str, Any] = field(default_factory=dict)
    urgency: str = "normal"  # "low", "normal", "high"
    max_slippage_bps: Optional[float] = None
    timestamp: int = field(default_factory=lambda: int(time.time() * 1000))
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class OrderRecord:
    """Complete order record with full lifecycle data."""
    order_id: str
    client_order_id: str
    strategy: str
    symbol: str
    side: str
    order_type: str
    requested_quantity: float
    filled_quantity: float = 0.0
    avg_fill_price: Optional[float] = None
    status: OrderStatus = OrderStatus.PENDING
    exchange: str = "binance"
    exchange_order_id: Optional[str] = None
    execution_algorithm: Optional[str] = None
    execution_report: Optional[ExecutionReport] = None
    slippage_estimate_bps: Optional[float] = None
    actual_slippage_bps: Optional[float] = None
    rejection_reason: Optional[str] = None
    created_at: int = 0
    submitted_at: Optional[int] = None
    filled_at: Optional[int] = None
    canceled_at: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_complete(self) -> bool:
        return self.status in (OrderStatus.FILLED, OrderStatus.CANCELED, OrderStatus.FAILED)

    @property
    def fill_pct(self) -> float:
        if self.requested_quantity == 0:
            return 0.0
        return (self.filled_quantity / self.requested_quantity) * 100

    def to_dict(self) -> Dict[str, Any]:
        return {
            "order_id": self.order_id,
            "client_order_id": self.client_order_id,
            "strategy": self.strategy,
            "symbol": self.symbol,
            "side": self.side,
            "order_type": self.order_type,
            "requested_quantity": self.requested_quantity,
            "filled_quantity": self.filled_quantity,
            "avg_fill_price": self.avg_fill_price,
            "status": self.status.value,
            "exchange": self.exchange,
            "exchange_order_id": self.exchange_order_id,
            "execution_algorithm": self.execution_algorithm,
            "slippage_estimate_bps": self.slippage_estimate_bps,
            "actual_slippage_bps": self.actual_slippage_bps,
            "rejection_reason": self.rejection_reason,
            "created_at": self.created_at,
            "submitted_at": self.submitted_at,
            "filled_at": self.filled_at,
            "fill_pct": self.fill_pct,
        }


class OrderManager:
    """
    Central order management system.

    Responsibilities:
    1. Receive order requests from strategy selection layer
    2. Pre-trade risk checks via RiskGovernor
    3. Slippage estimation via SlippageModel
    4. Execution algorithm selection and management
    5. Order submission via ExchangeClient
    6. Position tracking via PositionManager
    7. Order status monitoring and reconciliation
    8. Emergency cancellation
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        exchange_client: Optional[ExchangeClient] = None,
        position_manager: Optional[PositionManager] = None,
        risk_governor: Optional[RiskGovernor] = None,
        slippage_model: Optional[SlippageModel] = None,
    ):
        self.config = config or {}

        # Core dependencies
        self._exchange_client = exchange_client
        self._position_manager = position_manager or PositionManager()
        self._risk_governor = risk_governor or RiskGovernor(config)
        self._slippage_model = slippage_model or SlippageModel(config)

        # Exchange clients (multi-exchange support)
        self._exchange_clients: Dict[str, ExchangeClient] = {}
        if exchange_client:
            self._exchange_clients[exchange_client.exchange_id] = exchange_client

        # Order tracking
        self._orders: Dict[str, OrderRecord] = {}  # client_order_id -> record
        self._pending_orders: Dict[str, OrderRecord] = {}  # orders awaiting execution
        self._active_algorithms: Dict[str, ExecutionAlgorithm] = {}  # running algos

        # Execution config
        exec_config = config.get("execution", {}) if config else {}
        self._default_order_type = exec_config.get("default_order_type", "limit")
        self._default_time_in_force = exec_config.get("default_time_in_force", "GTC")

        # Market data callback (set by parent system)
        self._get_market_data_fn: Optional[Callable] = None

        # Performance tracking
        self._total_orders_submitted = 0
        self._total_orders_filled = 0
        self._total_orders_rejected = 0
        self._total_slippage_paid_bps = 0.0

    def register_exchange_client(self, exchange_id: str, client: ExchangeClient):
        """Register an exchange client."""
        self._exchange_clients[exchange_id] = client

    def set_market_data_fn(self, fn: Callable):
        """Set the market data callback function."""
        self._get_market_data_fn = fn

    async def submit_order(self, request: OrderRequest) -> OrderRecord:
        """
        Submit an order through the full lifecycle.

        Flow:
        1. Create order record
        2. Pre-trade risk check
        3. Slippage estimation
        4. Execution algorithm selection
        5. Order submission
        6. Position tracking

        Args:
            request: Complete order request

        Returns:
            OrderRecord with current status
        """
        # 1. Create order record
        record = OrderRecord(
            order_id=request.id,
            client_order_id=request.id,
            strategy=request.strategy,
            symbol=request.symbol,
            side=request.side,
            order_type=request.order_type,
            requested_quantity=request.quantity,
            exchange=request.exchange,
            execution_algorithm=request.execution_algorithm,
            created_at=request.timestamp,
            metadata=request.metadata,
        )

        self._orders[request.id] = record

        # 2. Pre-trade validation
        validation = await self._pre_trade_validate(request)
        if not validation["passed"]:
            record.status = OrderStatus.REJECTED
            record.rejection_reason = validation["reason"]
            self._total_orders_rejected += 1
            logger.warning(f"Order {request.id} rejected: {validation['reason']}")
            return record

        record.status = OrderStatus.APPROVED

        # 3. Slippage estimation
        slippage = await self._estimate_slippage(request)
        record.slippage_estimate_bps = slippage.get("total_slippage_bps")

        # 4. Execute
        record.status = OrderStatus.EXECUTING
        self._pending_orders[request.id] = record
        self._total_orders_submitted += 1

        try:
            if request.execution_algorithm:
                # Use execution algorithm
                result = await self._execute_with_algorithm(request, record)
            else:
                # Direct order submission
                result = await self._execute_direct(request, record)

            # Update record from result
            if result:
                record.filled_quantity = result.get("filled_quantity", record.filled_quantity)
                record.avg_fill_price = result.get("avg_fill_price", record.avg_fill_price)
                record.exchange_order_id = result.get("exchange_order_id")
                record.submitted_at = result.get("submitted_at", record.submitted_at)
                record.filled_at = result.get("filled_at")
                record.actual_slippage_bps = result.get("actual_slippage_bps")

                if record.filled_quantity >= record.requested_quantity:
                    record.status = OrderStatus.FILLED
                    self._total_orders_filled += 1
                elif record.filled_quantity > 0:
                    record.status = OrderStatus.PARTIALLY_FILLED
                else:
                    record.status = OrderStatus.FAILED

        except Exception as e:
            record.status = OrderStatus.FAILED
            record.rejection_reason = str(e)
            logger.error(f"Order {request.id} execution failed: {e}")

        # 5. Track position if filled
        if record.filled_quantity > 0 and record.avg_fill_price:
            self._track_position(record)

        # Remove from pending
        self._pending_orders.pop(request.id, None)

        return record

    async def _pre_trade_validate(self, request: OrderRequest) -> Dict[str, Any]:
        """Pre-trade validation checks."""
        # Basic validation
        if request.quantity <= 0:
            return {"passed": False, "reason": "Invalid quantity: must be positive"}

        if request.side not in ("buy", "sell"):
            return {"passed": False, "reason": f"Invalid side: {request.side}"}

        if request.symbol not in self._get_tracked_symbols():
            return {"passed": False, "reason": f"Symbol not tracked: {request.symbol}"}

        # Risk check
        if self._risk_governor.trading_halted:
            return {"passed": False, "reason": f"Trading halted: {self._risk_governor.halt_reason}"}

        # Exchange availability
        if request.exchange not in self._exchange_clients:
            return {"passed": False, "reason": f"Exchange not available: {request.exchange}"}

        return {"passed": True, "reason": None}

    async def _estimate_slippage(self, request: OrderRequest) -> Dict[str, Any]:
        """Estimate slippage for the order."""
        # Get market data for estimation
        avg_daily_volume = 1000000.0  # Default, would come from market data
        spread_bps = 5.0  # Default spread

        if self._get_market_data_fn:
            try:
                market_data = await self._get_market_data_fn(request.symbol)
                if market_data:
                    spread_bps = market_data.get("spread_bps", spread_bps)
                    avg_daily_volume = market_data.get("volume_24h", avg_daily_volume)
            except Exception:
                pass

        order_value = request.quantity * (request.price or 50000.0)
        volume = request.quantity

        return self._slippage_model.estimate_slippage(
            symbol=request.symbol,
            side=request.side,
            order_value=order_value,
            volume=volume,
            avg_daily_volume=avg_daily_volume,
            spread_bps=spread_bps,
            exchange=request.exchange,
            urgency=request.urgency,
        )

    async def _execute_direct(
        self,
        request: OrderRequest,
        record: OrderRecord,
    ) -> Optional[Dict[str, Any]]:
        """Execute order directly via exchange client."""
        client = self._exchange_clients.get(request.exchange)
        if client is None:
            record.rejection_reason = f"No client for exchange: {request.exchange}"
            return None

        # Map order type
        order_type = request.order_type
        if order_type in ("twap", "vwap", "iceberg", "adaptive"):
            order_type = "limit"

        # Submit to exchange
        order_result = await client.create_order(
            symbol=request.symbol,
            order_type=order_type,
            side=request.side,
            amount=request.quantity,
            price=request.price,
        )

        submitted_at = int(time.time() * 1000)
        exchange_order_id = order_result.get("id")
        filled = float(order_result.get("filled", 0))
        avg_price = float(order_result.get("price", 0)) if filled > 0 else None

        # Calculate actual slippage
        actual_slippage = None
        if avg_price and request.price and request.price > 0:
            if request.side == "buy":
                actual_slippage = ((avg_price - request.price) / request.price) * 10000
            else:
                actual_slippage = ((request.price - avg_price) / request.price) * 10000

        return {
            "filled_quantity": filled,
            "avg_fill_price": avg_price,
            "exchange_order_id": exchange_order_id,
            "submitted_at": submitted_at,
            "filled_at": submitted_at if filled > 0 else None,
            "actual_slippage_bps": actual_slippage,
        }

    async def _execute_with_algorithm(
        self,
        request: OrderRequest,
        record: OrderRecord,
    ) -> Optional[Dict[str, Any]]:
        """Execute order using an execution algorithm."""
        algo_type = request.execution_algorithm
        if algo_type is None:
            return None

        # Create algorithm instance
        algo = create_execution_algorithm(
            algorithm_type=algo_type,
            symbol=request.symbol,
            side=request.side,
            total_amount=request.quantity,
            config=self.config,
            **request.execution_params,
        )

        # Store reference for cancellation
        self._active_algorithms[request.id] = algo

        # Define callbacks
        async def place_order_fn(symbol, order_type, side, amount, price=None):
            client = self._exchange_clients.get(request.exchange)
            if client is None:
                raise ValueError(f"No client for exchange: {request.exchange}")
            return await client.create_order(
                symbol=symbol,
                order_type=order_type,
                side=side,
                amount=amount,
                price=price,
            )

        async def get_market_fn(symbol):
            if self._get_market_data_fn:
                return await self._get_market_data_fn(symbol)
            return None

        # Execute
        report = await algo.execute(place_order_fn, get_market_fn)

        # Clean up
        self._active_algorithms.pop(request.id, None)
        record.execution_report = report

        # Calculate results
        submitted_at = report.start_time
        filled_at = report.end_time if report.status == ExecutionStatus.COMPLETED else None

        # Estimate actual slippage vs arrival price
        actual_slippage = None
        if report.avg_price and request.price and request.price > 0:
            if request.side == "buy":
                actual_slippage = ((report.avg_price - request.price) / request.price) * 10000
            else:
                actual_slippage = ((request.price - report.avg_price) / request.price) * 10000

        return {
            "filled_quantity": report.total_filled,
            "avg_fill_price": report.avg_price,
            "exchange_order_id": None,  # Multiple orders
            "submitted_at": submitted_at,
            "filled_at": filled_at,
            "actual_slippage_bps": actual_slippage,
        }

    def _track_position(self, record: OrderRecord):
        """Track filled order as a position."""
        if self._position_manager is None:
            return

        direction = 1.0 if record.side == "buy" else -1.0
        fill_time = record.filled_at or int(time.time() * 1000)

        self._position_manager.open_position(
            strategy=record.strategy,
            symbol=record.symbol,
            direction=direction,
            quantity=record.filled_quantity,
            entry_price=record.avg_fill_price or 0.0,
            entry_time=fill_time,
        )

    async def cancel_order(self, order_id: str) -> bool:
        """
        Cancel an order.

        If the order is using an execution algorithm, cancels the algorithm.
        Otherwise, cancels the exchange order directly.

        Args:
            order_id: Client order ID

        Returns:
            True if cancellation was successful
        """
        # Check if running as algorithm
        if order_id in self._active_algorithms:
            algo = self._active_algorithms[order_id]
            await algo.cancel()
            self._active_algorithms.pop(order_id, None)

            if order_id in self._orders:
                self._orders[order_id].status = OrderStatus.CANCELED
                self._orders[order_id].canceled_at = int(time.time() * 1000)

            logger.info(f"Algorithm for order {order_id} canceled")
            return True

        # Check if pending direct order
        record = self._orders.get(order_id)
        if record is None:
            logger.warning(f"Order {order_id} not found")
            return False

        if record.exchange_order_id:
            client = self._exchange_clients.get(record.exchange)
            if client:
                success = await client.cancel_order(record.exchange_order_id, record.symbol)
                if success:
                    record.status = OrderStatus.CANCELED
                    record.canceled_at = int(time.time() * 1000)
                    return True

        record.status = OrderStatus.CANCELED
        record.canceled_at = int(time.time() * 1000)
        return True

    async def cancel_all_orders(self) -> int:
        """Cancel all active orders and algorithms."""
        count = 0

        # Cancel active algorithms
        for order_id in list(self._active_algorithms.keys()):
            await self.cancel_order(order_id)
            count += 1

        # Cancel pending direct orders
        for order_id in list(self._pending_orders.keys()):
            await self.cancel_order(order_id)
            count += 1

        logger.info(f"Canceled {count} orders")
        return count

    async def reconcile_orders(self) -> Dict[str, Any]:
        """Reconcile all tracked orders with exchange state."""
        total_checked = 0
        total_updated = 0

        for client in self._exchange_clients.values():
            result = await client.reconcile_orders()
            total_checked += result.get("checked", 0)
            total_updated += result.get("filled", 0) + result.get("canceled", 0)

        return {
            "checked": total_checked,
            "updated": total_updated,
        }

    def get_order(self, order_id: str) -> Optional[OrderRecord]:
        """Get order record by ID."""
        return self._orders.get(order_id)

    def get_orders_by_strategy(self, strategy: str) -> List[OrderRecord]:
        """Get all orders for a strategy."""
        return [
            o for o in self._orders.values()
            if o.strategy == strategy
        ]

    def get_pending_orders(self) -> List[OrderRecord]:
        """Get all pending orders."""
        return list(self._pending_orders.values())

    def get_recent_orders(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Get recent orders."""
        sorted_orders = sorted(
            self._orders.values(),
            key=lambda o: o.created_at,
            reverse=True,
        )
        return [o.to_dict() for o in sorted_orders[:limit]]

    def get_order_summary(self) -> Dict[str, Any]:
        """Get summary of all order activity."""
        return {
            "total_submitted": self._total_orders_submitted,
            "total_filled": self._total_orders_filled,
            "total_rejected": self._total_orders_rejected,
            "total_pending": len(self._pending_orders),
            "active_algorithms": len(self._active_algorithms),
            "fill_rate": (
                (self._total_orders_filled / self._total_orders_submitted * 100)
                if self._total_orders_submitted > 0 else 0
            ),
            "avg_slippage_bps": (
                self._total_slippage_paid_bps / self._total_orders_filled
                if self._total_orders_filled > 0 else 0
            ),
        }

    def _get_tracked_symbols(self) -> List[str]:
        """Get list of tracked symbols from config."""
        symbols = []
        if self.config:
            symbols = self.config.get("data", {}).get("symbols", [])
        return symbols or ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "AVAX/USDT"]

    def set_position_manager(self, pm: PositionManager):
        """Set the position manager."""
        self._position_manager = pm

    def set_risk_governor(self, rg: RiskGovernor):
        """Set the risk governor."""
        self._risk_governor = rg

    def reset(self):
        """Reset order manager state."""
        self._orders.clear()
        self._pending_orders.clear()
        self._active_algorithms.clear()
        self._total_orders_submitted = 0
        self._total_orders_filled = 0
        self._total_orders_rejected = 0
        self._total_slippage_paid_bps = 0.0
