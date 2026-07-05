"""
Execution Algorithms (L4)
=========================
Advanced order execution algorithms to minimize market impact
and achieve best execution.

Implements:
- TWAP (Time-Weighted Average Price): Slices orders evenly over time
- VWAP (Volume-Weighted Average Price): Slices orders according to volume profile
- Iceberg: Hides order size by showing only a portion
- Adaptive: Dynamically adjusts based on market conditions
- SOR (Smart Order Routing): Routes orders across multiple exchanges for best execution

Operational Reality Check:
- ✅ TWAP with configurable slices and intervals
- ✅ VWAP with volume profile alignment
- ✅ Iceberg with configurable visible size
- ✅ Adaptive execution with market condition awareness
- ✅ SOR with multi-exchange routing, split-order execution, and fallback
- ✅ Execution analytics and reporting
"""

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class ExecutionStatus(Enum):
    """Execution algorithm status."""
    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"


class ExecutionAlgorithmType(Enum):
    """Supported execution algorithm types."""
    TWAP = "twap"
    VWAP = "vwap"
    ICEBERG = "iceberg"
    ADAPTIVE = "adaptive"
    SOR = "sor"


@dataclass
class ExecutionSlice:
    """A single execution slice."""
    slice_id: int
    timestamp: int
    side: str
    amount: float
    price: Optional[float] = None
    filled_amount: float = 0.0
    avg_fill_price: Optional[float] = None
    status: str = "pending"  # pending, submitted, filled, failed
    order_id: Optional[str] = None
    slippage_bps: Optional[float] = None
    error: Optional[str] = None


@dataclass
class ExecutionReport:
    """Complete execution report for an algorithm run."""
    algorithm: str
    symbol: str
    side: str
    total_amount: float
    total_filled: float
    avg_price: Optional[float]
    start_time: int
    end_time: Optional[int]
    status: ExecutionStatus
    n_slices: int
    n_filled_slices: int
    total_slippage_bps: Optional[float]
    slices: List[Dict[str, Any]] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


class SORRoutingStrategy(Enum):
    """Routing strategy for Smart Order Routing."""
    BEST_PRICE = "best_price"
    LOWEST_FEE = "lowest_fee"
    FASTEST_FILL = "fastest_fill"
    BALANCED = "balanced"


@dataclass
class ExchangeRoute:
    """Represents a potential exchange route for order execution."""
    exchange: str
    price: float
    liquidity: float
    fee_bps: float
    latency_ms: float
    score: float = 0.0
    reliability: float = 1.0
    last_health_check: Optional[int] = None
    consecutive_failures: int = 0
    is_active: bool = True


class ExecutionAlgorithm(ABC):
    """
    Abstract base class for execution algorithms.
    """

    def __init__(
        self,
        symbol: str,
        side: str,
        total_amount: float,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.symbol = symbol
        self.side = side
        self.total_amount = total_amount
        self.config = config or {}

        self.status = ExecutionStatus.PENDING
        self.slices: List[ExecutionSlice] = []
        self.errors: List[str] = []

        self._start_time: Optional[int] = None
        self._end_time: Optional[int] = None
        self._total_filled: float = 0.0
        self._total_cost: float = 0.0
        self._avg_price: Optional[float] = None

    @abstractmethod
    async def execute(
        self,
        place_order_fn: Callable,
        get_market_fn: Callable,
    ) -> ExecutionReport:
        """
        Execute the algorithm.

        Args:
            place_order_fn: Async function to place orders
            get_market_fn: Async function to get market data

        Returns:
            ExecutionReport with results
        """
        pass

    async def cancel(self):
        """Cancel the execution algorithm."""
        self.status = ExecutionStatus.CANCELED
        self._end_time = int(time.time() * 1000)
        logger.info(f"Execution algorithm canceled for {self.symbol}")

    def get_progress(self) -> Dict[str, Any]:
        """Get current execution progress."""
        return {
            "symbol": self.symbol,
            "side": self.side,
            "status": self.status.value,
            "total_amount": self.total_amount,
            "total_filled": self._total_filled,
            "fill_pct": (self._total_filled / self.total_amount * 100) if self.total_amount > 0 else 0,
            "avg_price": self._avg_price,
            "n_slices": len(self.slices),
            "n_filled": sum(1 for s in self.slices if s.status == "filled"),
            "errors": self.errors[-5:] if self.errors else [],
        }

    def _build_report(self) -> ExecutionReport:
        """Build execution report from current state."""
        return ExecutionReport(
            algorithm=self.__class__.__name__,
            symbol=self.symbol,
            side=self.side,
            total_amount=self.total_amount,
            total_filled=self._total_filled,
            avg_price=self._avg_price,
            start_time=self._start_time or 0,
            end_time=self._end_time,
            status=self.status,
            n_slices=len(self.slices),
            n_filled_slices=sum(1 for s in self.slices if s.status == "filled"),
            total_slippage_bps=None,
            slices=[s.__dict__ for s in self.slices],
            errors=self.errors,
        )


class TWAPAlgorithm(ExecutionAlgorithm):
    """
    Time-Weighted Average Price execution.

    Slices the order evenly over a specified time period,
    submitting each slice at regular intervals.
    """

    def __init__(
        self,
        symbol: str,
        side: str,
        total_amount: float,
        n_slices: int = 10,
        interval_seconds: int = 30,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(symbol, side, total_amount, config)

        exec_config = (config or {}).get("execution", {}).get("twap", {})
        self.n_slices = max(exec_config.get("min_slices", 5), min(n_slices, exec_config.get("max_slices", 20)))
        self.interval_seconds = max(exec_config.get("min_interval_seconds", 10), interval_seconds)

        # Slice size (may adjust for rounding)
        self.slice_amount = total_amount / self.n_slices

        logger.info(
            f"TWAP initialized: {side} {total_amount} {symbol} "
            f"in {self.n_slices} slices @ {self.interval_seconds}s intervals"
        )

    async def execute(
        self,
        place_order_fn: Callable,
        get_market_fn: Callable,
    ) -> ExecutionReport:
        """Execute TWAP algorithm."""
        self.status = ExecutionStatus.RUNNING
        self._start_time = int(time.time() * 1000)

        remaining = self.total_amount

        for i in range(self.n_slices):
            if self.status in (ExecutionStatus.CANCELED, ExecutionStatus.FAILED):
                break

            # Calculate slice size (last slice gets remainder)
            slice_amount = self.slice_amount if i < self.n_slices - 1 else remaining
            slice_amount = min(slice_amount, remaining)

            if slice_amount <= 0:
                break

            # Get current market data
            market_data = await get_market_fn(self.symbol)
            current_price = None
            if market_data:
                if self.side == "buy":
                    current_price = market_data.get("ask", market_data.get("last"))
                else:
                    current_price = market_data.get("bid", market_data.get("last"))

            # Create slice
            slice_obj = ExecutionSlice(
                slice_id=i,
                timestamp=int(time.time() * 1000),
                side=self.side,
                amount=slice_amount,
                price=current_price,
            )

            # Place the order
            try:
                order_result = await place_order_fn(
                    symbol=self.symbol,
                    order_type="limit",
                    side=self.side,
                    amount=slice_amount,
                    price=current_price,
                )

                slice_obj.order_id = order_result.get("id")
                slice_obj.status = "submitted"

                # Check if filled immediately
                filled = float(order_result.get("filled", 0))
                if filled > 0:
                    slice_obj.filled_amount = filled
                    slice_obj.avg_fill_price = float(order_result.get("price", current_price or 0))
                    slice_obj.status = "filled"
                    self._total_filled += filled
                    self._total_cost += filled * (slice_obj.avg_fill_price or 0)

            except Exception as e:
                slice_obj.status = "failed"
                slice_obj.error = str(e)
                self.errors.append(f"Slice {i}: {e}")
                logger.error(f"TWAP slice {i} failed: {e}")

            self.slices.append(slice_obj)
            remaining -= slice_amount

            # Wait for next interval (skip wait on last slice)
            if i < self.n_slices - 1:
                await asyncio.sleep(self.interval_seconds)

        # Calculate average price
        if self._total_filled > 0:
            self._avg_price = self._total_cost / self._total_filled

        self._end_time = int(time.time() * 1000)
        self.status = ExecutionStatus.COMPLETED if not self.errors else ExecutionStatus.FAILED

        logger.info(
            f"TWAP completed: filled {self._total_filled}/{self.total_amount} "
            f"@ avg {self._avg_price}"
        )

        return self._build_report()


class VWAPAlgorithm(ExecutionAlgorithm):
    """
    Volume-Weighted Average Price execution.

    Slices the order according to a volume profile to align
    with natural trading volume, minimizing market impact.
    """

    def __init__(
        self,
        symbol: str,
        side: str,
        total_amount: float,
        volume_profile: Optional[List[float]] = None,
        n_periods: int = 13,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(symbol, side, total_amount, config)

        if volume_profile is not None:
            # Normalize volume profile
            total_vol = sum(volume_profile)
            if total_vol > 0:
                self.volume_profile = [v / total_vol for v in volume_profile]
            else:
                self.volume_profile = [1.0 / n_periods] * n_periods
        else:
            # Default: uniform distribution
            self.volume_profile = [1.0 / n_periods] * n_periods

        self.n_periods = len(self.volume_profile)

        logger.info(
            f"VWAP initialized: {side} {total_amount} {symbol} "
            f"in {self.n_periods} periods"
        )

    async def execute(
        self,
        place_order_fn: Callable,
        get_market_fn: Callable,
    ) -> ExecutionReport:
        """Execute VWAP algorithm."""
        self.status = ExecutionStatus.RUNNING
        self._start_time = int(time.time() * 1000)

        remaining = self.total_amount

        for i, vol_fraction in enumerate(self.volume_profile):
            if self.status in (ExecutionStatus.CANCELED, ExecutionStatus.FAILED):
                break

            # Calculate slice size based on volume profile
            slice_amount = self.total_amount * vol_fraction
            slice_amount = min(slice_amount, remaining)

            if slice_amount <= 0:
                continue

            # Get current market data
            market_data = await get_market_fn(self.symbol)
            current_price = None
            if market_data:
                if self.side == "buy":
                    current_price = market_data.get("ask", market_data.get("last"))
                else:
                    current_price = market_data.get("bid", market_data.get("last"))

            # Create slice
            slice_obj = ExecutionSlice(
                slice_id=i,
                timestamp=int(time.time() * 1000),
                side=self.side,
                amount=slice_amount,
                price=current_price,
            )

            # Place the order
            try:
                order_result = await place_order_fn(
                    symbol=self.symbol,
                    order_type="limit",
                    side=self.side,
                    amount=slice_amount,
                    price=current_price,
                )

                slice_obj.order_id = order_result.get("id")
                slice_obj.status = "submitted"

                filled = float(order_result.get("filled", 0))
                if filled > 0:
                    slice_obj.filled_amount = filled
                    slice_obj.avg_fill_price = float(order_result.get("price", current_price or 0))
                    slice_obj.status = "filled"
                    self._total_filled += filled
                    self._total_cost += filled * (slice_obj.avg_fill_price or 0)

            except Exception as e:
                slice_obj.status = "failed"
                slice_obj.error = str(e)
                self.errors.append(f"Period {i}: {e}")

            self.slices.append(slice_obj)
            remaining -= slice_amount

            # Adaptive wait based on volume profile
            # Shorter wait for high-volume periods
            wait_time = max(5, int(60 * (1.0 - vol_fraction)))
            if i < self.n_periods - 1:
                await asyncio.sleep(wait_time)

        # Calculate average price
        if self._total_filled > 0:
            self._avg_price = self._total_cost / self._total_filled

        self._end_time = int(time.time() * 1000)
        self.status = ExecutionStatus.COMPLETED if not self.errors else ExecutionStatus.FAILED

        logger.info(
            f"VWAP completed: filled {self._total_filled}/{self.total_amount} "
            f"@ avg {self._avg_price}"
        )

        return self._build_report()


class IcebergAlgorithm(ExecutionAlgorithm):
    """
    Iceberg order execution.

    Shows only a portion of the total order size to the market,
    refreshing the visible size as each portion fills.
    """

    def __init__(
        self,
        symbol: str,
        side: str,
        total_amount: float,
        visible_size: Optional[float] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(symbol, side, total_amount, config)

        exec_config = (config or {}).get("execution", {}).get("iceberg", {})
        min_visible_pct = exec_config.get("min_visible_pct", 0.10)
        max_visible_pct = exec_config.get("max_visible_pct", 0.50)

        if visible_size is not None:
            self.visible_size = min(visible_size, total_amount * max_visible_pct)
            self.visible_size = max(self.visible_size, total_amount * min_visible_pct)
        else:
            self.visible_size = total_amount * 0.25  # Default: show 25%

        self._refresh_count = 0

        logger.info(
            f"Iceberg initialized: {side} {total_amount} {symbol} "
            f"visible={self.visible_size:.4f}"
        )

    async def execute(
        self,
        place_order_fn: Callable,
        get_market_fn: Callable,
    ) -> ExecutionReport:
        """Execute Iceberg algorithm."""
        self.status = ExecutionStatus.RUNNING
        self._start_time = int(time.time() * 1000)

        remaining = self.total_amount
        current_visible = min(self.visible_size, remaining)

        while remaining > 0 and self.status not in (ExecutionStatus.CANCELED, ExecutionStatus.FAILED):
            # Get current market data
            market_data = await get_market_fn(self.symbol)
            current_price = None
            if market_data:
                if self.side == "buy":
                    current_price = market_data.get("ask", market_data.get("last"))
                else:
                    current_price = market_data.get("bid", market_data.get("last"))

            # Place visible portion
            slice_amount = min(current_visible, remaining)
            slice_obj = ExecutionSlice(
                slice_id=self._refresh_count,
                timestamp=int(time.time() * 1000),
                side=self.side,
                amount=slice_amount,
                price=current_price,
            )

            try:
                order_result = await place_order_fn(
                    symbol=self.symbol,
                    order_type="limit",
                    side=self.side,
                    amount=slice_amount,
                    price=current_price,
                )

                slice_obj.order_id = order_result.get("id")
                slice_obj.status = "submitted"

                filled = float(order_result.get("filled", 0))
                if filled > 0:
                    slice_obj.filled_amount = filled
                    slice_obj.avg_fill_price = float(order_result.get("price", current_price or 0))
                    slice_obj.status = "filled"
                    self._total_filled += filled
                    self._total_cost += filled * (slice_obj.avg_fill_price or 0)
                    remaining -= filled

            except Exception as e:
                slice_obj.status = "failed"
                slice_obj.error = str(e)
                self.errors.append(f"Refresh {self._refresh_count}: {e}")

            self.slices.append(slice_obj)
            self._refresh_count += 1

            # Wait for the slice to fill or timeout
            if remaining > 0:
                await asyncio.sleep(5)

        # Calculate average price
        if self._total_filled > 0:
            self._avg_price = self._total_cost / self._total_filled

        self._end_time = int(time.time() * 1000)
        self.status = ExecutionStatus.COMPLETED if not self.errors else ExecutionStatus.FAILED

        logger.info(
            f"Iceberg completed: filled {self._total_filled}/{self.total_amount} "
            f"@ avg {self._avg_price} in {self._refresh_count} refreshes"
        )

        return self._build_report()


class AdaptiveAlgorithm(ExecutionAlgorithm):
    """
    Adaptive execution algorithm.

    Dynamically adjusts slice size and timing based on:
    - Current market volatility
    - Bid-ask spread
    - Order book depth
    - Recent fill rates
    """

    def __init__(
        self,
        symbol: str,
        side: str,
        total_amount: float,
        max_duration_seconds: int = 300,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(symbol, side, total_amount, config)

        self.max_duration_seconds = max_duration_seconds
        self._min_slice_size = total_amount * 0.02  # 2% minimum slice
        self._max_slice_size = total_amount * 0.20  # 20% maximum slice

        # Adaptive state
        self._current_volatility: float = 0.0
        self._current_spread_bps: float = 0.0
        self._recent_fill_rate: float = 1.0
        self._aggression_level: float = 0.5  # 0 (passive) to 1 (aggressive)

        logger.info(
            f"Adaptive initialized: {side} {total_amount} {symbol} "
            f"max_duration={max_duration_seconds}s"
        )

    async def execute(
        self,
        place_order_fn: Callable,
        get_market_fn: Callable,
    ) -> ExecutionReport:
        """Execute Adaptive algorithm."""
        self.status = ExecutionStatus.RUNNING
        self._start_time = int(time.time() * 1000)

        remaining = self.total_amount
        slice_id = 0
        start_time = time.time()

        while remaining > 0 and self.status not in (ExecutionStatus.CANCELED, ExecutionStatus.FAILED):
            # Check time limit
            elapsed = time.time() - start_time
            if elapsed >= self.max_duration_seconds:
                logger.warning(f"Adaptive execution reached max duration for {self.symbol}")
                # Switch to market order for remaining
                if remaining > 0:
                    try:
                        order_result = await place_order_fn(
                            symbol=self.symbol,
                            order_type="market",
                            side=self.side,
                            amount=remaining,
                        )
                        slice_obj = ExecutionSlice(
                            slice_id=slice_id,
                            timestamp=int(time.time() * 1000),
                            side=self.side,
                            amount=remaining,
                            status="submitted",
                            order_id=order_result.get("id"),
                        )
                        filled = float(order_result.get("filled", 0))
                        if filled > 0:
                            slice_obj.filled_amount = filled
                            slice_obj.avg_fill_price = float(order_result.get("price", 0))
                            slice_obj.status = "filled"
                            self._total_filled += filled
                            self._total_cost += filled * (slice_obj.avg_fill_price or 0)
                        self.slices.append(slice_obj)
                    except Exception as e:
                        self.errors.append(f"Final market order failed: {e}")
                    remaining = 0
                break

            # Get current market data
            market_data = await get_market_fn(self.symbol)
            current_price = None
            if market_data:
                if self.side == "buy":
                    current_price = market_data.get("ask", market_data.get("last"))
                else:
                    current_price = market_data.get("bid", market_data.get("last"))

                # Update market conditions
                self._current_spread_bps = market_data.get("spread_bps", 5.0)
                self._current_volatility = market_data.get("volatility", 0.0)

            # Adjust aggression based on remaining time and market conditions
            time_remaining_pct = 1.0 - (elapsed / self.max_duration_seconds)
            self._aggression_level = min(1.0, max(0.1, 1.0 - time_remaining_pct))

            # Adjust slice size based on aggression
            if self._current_spread_bps > 10:
                # Wide spread: be more passive
                slice_pct = 0.03 * (1.0 - self._aggression_level)
            elif self._current_volatility > 0.02:
                # High volatility: smaller slices
                slice_pct = 0.05 * (1.0 - self._aggression_level * 0.5)
            else:
                # Normal conditions: moderate slices
                slice_pct = 0.08 * (1.0 + self._aggression_level)

            slice_pct = max(0.02, min(0.20, slice_pct))
            slice_amount = max(self._min_slice_size, min(self._max_slice_size, remaining * slice_pct))
            slice_amount = min(slice_amount, remaining)

            if slice_amount <= 0:
                break

            # Create and place slice
            slice_obj = ExecutionSlice(
                slice_id=slice_id,
                timestamp=int(time.time() * 1000),
                side=self.side,
                amount=slice_amount,
                price=current_price,
            )

            try:
                order_type = "market" if self._aggression_level > 0.8 else "limit"
                order_result = await place_order_fn(
                    symbol=self.symbol,
                    order_type=order_type,
                    side=self.side,
                    amount=slice_amount,
                    price=current_price if order_type == "limit" else None,
                )

                slice_obj.order_id = order_result.get("id")
                slice_obj.status = "submitted"

                filled = float(order_result.get("filled", 0))
                if filled > 0:
                    slice_obj.filled_amount = filled
                    slice_obj.avg_fill_price = float(order_result.get("price", current_price or 0))
                    slice_obj.status = "filled"
                    self._total_filled += filled
                    self._total_cost += filled * (slice_obj.avg_fill_price or 0)
                    remaining -= filled

                    # Update fill rate
                    self._recent_fill_rate = 0.9 * self._recent_fill_rate + 0.1 * (filled / slice_amount)

            except Exception as e:
                slice_obj.status = "failed"
                slice_obj.error = str(e)
                self.errors.append(f"Slice {slice_id}: {e}")

            self.slices.append(slice_obj)
            slice_id += 1

            # Adaptive wait
            wait_time = max(2, int(10 * (1.0 - self._aggression_level)))
            if remaining > 0:
                await asyncio.sleep(wait_time)

        # Calculate average price
        if self._total_filled > 0:
            self._avg_price = self._total_cost / self._total_filled

        self._end_time = int(time.time() * 1000)
        self.status = ExecutionStatus.COMPLETED if not self.errors else ExecutionStatus.FAILED

        logger.info(
            f"Adaptive completed: filled {self._total_filled}/{self.total_amount} "
            f"@ avg {self._avg_price} in {time.time() - start_time:.1f}s"
        )

        return self._build_report()


class SORAlgorithm(ExecutionAlgorithm):
    """
    Smart Order Routing (SOR) execution algorithm.

    Routes orders across multiple exchanges to achieve best execution
    by considering:
    - Price across venues
    - Available liquidity
    - Trading fees
    - Exchange latency
    - Exchange reliability / health

    Supports multiple routing strategies:
    - BEST_PRICE: Route to the exchange with the best price
    - LOWEST_FEE: Route to the exchange with the lowest total fee
    - FASTEST_FILL: Route to the exchange with lowest latency
    - BALANCED: Weighted score combining all factors
    """

    def __init__(
        self,
        symbol: str,
        side: str,
        total_amount: float,
        exchanges: Optional[List[Dict[str, Any]]] = None,
        routing_strategy: str = "balanced",
        split_across_exchanges: bool = False,
        fallback_enabled: bool = True,
        max_slippage_bps: float = 50.0,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(symbol, side, total_amount, config)

        exec_config = (config or {}).get("execution", {}).get("sor", {})

        # Exchange definitions: list of dicts with keys:
        # name, price, liquidity, fee_bps, latency_ms, reliability
        self.exchanges: List[ExchangeRoute] = []
        if exchanges:
            for ex in exchanges:
                self.exchanges.append(ExchangeRoute(
                    exchange=ex.get("name", "unknown"),
                    price=float(ex.get("price", 0)),
                    liquidity=float(ex.get("liquidity", 0)),
                    fee_bps=float(ex.get("fee_bps", 10)),
                    latency_ms=float(ex.get("latency_ms", 100)),
                    reliability=float(ex.get("reliability", 0.99)),
                    last_health_check=int(time.time() * 1000),
                ))

        # Parse routing strategy
        strategy_map = {
            "best_price": SORRoutingStrategy.BEST_PRICE,
            "lowest_fee": SORRoutingStrategy.LOWEST_FEE,
            "fastest_fill": SORRoutingStrategy.FASTEST_FILL,
            "balanced": SORRoutingStrategy.BALANCED,
        }
        self.routing_strategy = strategy_map.get(
            routing_strategy.lower(),
            SORRoutingStrategy.BALANCED,
        )

        self.split_across_exchanges = split_across_exchanges or exec_config.get("split_across_exchanges", False)
        self.fallback_enabled = fallback_enabled if exec_config.get("fallback_enabled", True) else fallback_enabled
        self.max_slippage_bps = max_slippage_bps

        # Latency tracking
        self._exchange_latency: Dict[str, List[float]] = {}
        self._health_check_interval_ms: int = exec_config.get("health_check_interval_ms", 30000)
        self._last_health_check_time: int = 0

        # Slice tracking
        self._slice_id_counter: int = 0
        self._route_attempts: Dict[str, int] = {}

        logger.info(
            f"SOR initialized: {side} {total_amount} {symbol} "
            f"strategy={self.routing_strategy.value} "
            f"exchanges={len(self.exchanges)} "
            f"split={self.split_across_exchanges} "
            f"fallback={self.fallback_enabled}"
        )

    def _score_exchanges(self) -> List[ExchangeRoute]:
        """
        Score all exchanges based on the current routing strategy.

        Returns:
            List of ExchangeRoute sorted by score descending
        """
        if not self.exchanges:
            return []

        # Normalize factors to 0-1 range
        prices = [e.price for e in self.exchanges if e.price > 0]
        fees = [e.fee_bps for e in self.exchanges]
        latencies = [e.latency_ms for e in self.exchanges]
        liquidities = [e.liquidity for e in self.exchanges]

        max_price = max(prices) if prices else 1
        min_price = min(prices) if prices else 0
        max_fee = max(fees) if fees else 1
        max_latency = max(latencies) if latencies else 1
        max_liquidity = max(liquidities) if liquidities else 1

        price_range = max_price - min_price if max_price != min_price else 1

        for route in self.exchanges:
            if not route.is_active:
                route.score = -1.0
                continue

            # Price score: lower price = higher score (for buys)
            # For sells, higher price = higher score
            if route.price > 0:
                if self.side == "buy":
                    price_score = 1.0 - ((route.price - min_price) / price_range)
                else:
                    price_score = (route.price - min_price) / price_range
            else:
                price_score = 0.0

            # Fee score: lower fee = higher score
            fee_score = 1.0 - (route.fee_bps / max_fee) if max_fee > 0 else 1.0

            # Latency score: lower latency = higher score
            latency_score = 1.0 - (route.latency_ms / max_latency) if max_latency > 0 else 1.0

            # Liquidity score: higher liquidity = higher score
            liquidity_score = route.liquidity / max_liquidity if max_liquidity > 0 else 0.0

            # Reliability score
            reliability_score = route.reliability * (1.0 - (route.consecutive_failures * 0.2))
            reliability_score = max(0.0, reliability_score)

            # Combine based on strategy
            if self.routing_strategy == SORRoutingStrategy.BEST_PRICE:
                route.score = price_score * 0.7 + fee_score * 0.15 + liquidity_score * 0.1 + reliability_score * 0.05
            elif self.routing_strategy == SORRoutingStrategy.LOWEST_FEE:
                route.score = fee_score * 0.6 + price_score * 0.2 + liquidity_score * 0.1 + reliability_score * 0.1
            elif self.routing_strategy == SORRoutingStrategy.FASTEST_FILL:
                route.score = latency_score * 0.5 + liquidity_score * 0.25 + reliability_score * 0.15 + price_score * 0.1
            else:  # BALANCED
                route.score = (
                    price_score * 0.30 +
                    fee_score * 0.20 +
                    latency_score * 0.15 +
                    liquidity_score * 0.20 +
                    reliability_score * 0.15
                )

        # Sort by score descending
        scored = [e for e in self.exchanges if e.score >= 0]
        scored.sort(key=lambda x: x.score, reverse=True)
        return scored

    def _select_route(self, scored_routes: List[ExchangeRoute]) -> Optional[ExchangeRoute]:
        """
        Select the best route from scored exchanges.

        Args:
            scored_routes: List of ExchangeRoute sorted by score

        Returns:
            Best ExchangeRoute or None if no routes available
        """
        if not scored_routes:
            return None

        # Pick the highest-scored active exchange
        for route in scored_routes:
            if route.is_active and route.consecutive_failures < 3:
                return route

        # If all have failures, pick the one with fewest
        if scored_routes:
            scored_routes.sort(key=lambda x: x.consecutive_failures)
            return scored_routes[0]

        return None

    async def _check_exchange_health(
        self,
        get_market_fn: Callable,
        exchange_name: str,
    ) -> bool:
        """
        Check if an exchange is healthy by querying market data.

        Args:
            get_market_fn: Async function to get market data
            exchange_name: Name of the exchange to check

        Returns:
            True if exchange is healthy
        """
        try:
            # Attempt to get market data for the exchange
            market_data = await get_market_fn(self.symbol, exchange=exchange_name)
            if market_data and "error" not in market_data:
                return True
            return False
        except Exception:
            return False

    async def _monitor_latency(
        self,
        place_order_fn: Callable,
        exchange_name: str,
    ) -> float:
        """
        Measure round-trip latency to an exchange.

        Args:
            place_order_fn: Async function to place orders
            exchange_name: Name of the exchange

        Returns:
            Latency in milliseconds
        """
        start = time.time()
        try:
            # Send a small test signal (e.g., fetch balance or status)
            # We use a lightweight call rather than an actual order
            await place_order_fn(
                symbol=self.symbol,
                order_type="status_check",
                side=self.side,
                amount=0,
                exchange=exchange_name,
            )
        except Exception:
            pass
        elapsed_ms = (time.time() - start) * 1000

        # Track latency history (keep last 10 measurements)
        if exchange_name not in self._exchange_latency:
            self._exchange_latency[exchange_name] = []
        self._exchange_latency[exchange_name].append(elapsed_ms)
        if len(self._exchange_latency[exchange_name]) > 10:
            self._exchange_latency[exchange_name].pop(0)

        # Update route with smoothed latency
        for route in self.exchanges:
            if route.exchange == exchange_name:
                latencies = self._exchange_latency[exchange_name]
                route.latency_ms = sum(latencies) / len(latencies)
                break

        return elapsed_ms

    async def _execute_on_exchange(
        self,
        place_order_fn: Callable,
        exchange_name: str,
        amount: float,
        price: Optional[float] = None,
    ) -> Tuple[bool, float, Optional[float], Optional[str]]:
        """
        Execute a slice on a specific exchange.

        Args:
            place_order_fn: Async function to place orders
            exchange_name: Target exchange
            amount: Amount to execute
            price: Target price (None for market order)

        Returns:
            Tuple of (success, filled_amount, avg_price, order_id)
        """
        try:
            order_result = await place_order_fn(
                symbol=self.symbol,
                order_type="limit" if price else "market",
                side=self.side,
                amount=amount,
                price=price,
                exchange=exchange_name,
            )

            order_id = order_result.get("id")
            filled = float(order_result.get("filled", 0))
            avg_price = float(order_result.get("price", price or 0)) if filled > 0 else None

            # Track route attempt
            self._route_attempts[exchange_name] = self._route_attempts.get(exchange_name, 0) + 1

            # Update route reliability on success
            for route in self.exchanges:
                if route.exchange == exchange_name:
                    route.consecutive_failures = 0
                    route.last_health_check = int(time.time() * 1000)
                    break

            return True, filled, avg_price, order_id

        except Exception as e:
            logger.warning(f"SOR execution failed on {exchange_name}: {e}")

            # Track failure
            self._route_attempts[exchange_name] = self._route_attempts.get(exchange_name, 0) + 1
            for route in self.exchanges:
                if route.exchange == exchange_name:
                    route.consecutive_failures += 1
                    if route.consecutive_failures >= 3:
                        route.is_active = False
                        logger.warning(f"SOR marking {exchange_name} as inactive after {route.consecutive_failures} failures")
                    break

            return False, 0.0, None, None

    async def execute(
        self,
        place_order_fn: Callable,
        get_market_fn: Callable,
    ) -> ExecutionReport:
        """
        Execute the SOR algorithm.

        Routes slices across exchanges based on the configured strategy,
        with fallback support if primary routes fail.

        Args:
            place_order_fn: Async function to place orders
            get_market_fn: Async function to get market data

        Returns:
            ExecutionReport with results
        """
        self.status = ExecutionStatus.RUNNING
        self._start_time = int(time.time() * 1000)

        remaining = self.total_amount
        start_time = time.time()

        # Initial health check of all exchanges
        now_ms = int(time.time() * 1000)
        for route in self.exchanges:
            is_healthy = await self._check_exchange_health(get_market_fn, route.exchange)
            route.is_active = is_healthy
            route.last_health_check = now_ms
            if not is_healthy:
                logger.warning(f"SOR: Exchange {route.exchange} is unhealthy at start")

        self._last_health_check_time = now_ms

        # Main execution loop
        while remaining > 0 and self.status not in (ExecutionStatus.CANCELED, ExecutionStatus.FAILED):
            # Periodic health checks
            now_ms = int(time.time() * 1000)
            if now_ms - self._last_health_check_time >= self._health_check_interval_ms:
                for route in self.exchanges:
                    if not route.is_active:
                        # Re-check inactive exchanges
                        is_healthy = await self._check_exchange_health(get_market_fn, route.exchange)
                        if is_healthy:
                            route.is_active = True
                            route.consecutive_failures = 0
                            logger.info(f"SOR: Exchange {route.exchange} recovered")
                self._last_health_check_time = now_ms

            # Get current market data for all exchanges
            market_data = await get_market_fn(self.symbol)
            if market_data:
                # Update exchange prices from market data
                for route in self.exchanges:
                    ex_data = market_data.get(route.exchange, {})
                    if ex_data:
                        if self.side == "buy":
                            route.price = float(ex_data.get("ask", ex_data.get("last", route.price)))
                        else:
                            route.price = float(ex_data.get("bid", ex_data.get("last", route.price)))
                        route.liquidity = float(ex_data.get("volume", route.liquidity))

            # Score and rank exchanges
            scored_routes = self._score_exchanges()

            if not scored_routes:
                self.errors.append("No available exchanges for routing")
                break

            if self.split_across_exchanges and len(scored_routes) >= 2:
                # Split order across top exchanges proportionally
                top_routes = scored_routes[:min(3, len(scored_routes))]
                total_score = sum(max(0, r.score) for r in top_routes)

                if total_score <= 0:
                    # Fall back to single route
                    best_route = self._select_route(scored_routes)
                    if best_route is None:
                        self.errors.append("No valid route selected")
                        break
                    top_routes = [best_route]
                    total_score = max(0.1, best_route.score)

                for route in top_routes:
                    if remaining <= 0:
                        break

                    # Allocate proportionally
                    weight = max(0.1, route.score) / total_score if total_score > 0 else 1.0 / len(top_routes)
                    slice_amount = min(remaining * weight, remaining)
                    slice_amount = min(slice_amount, remaining)

                    if slice_amount <= 0:
                        continue

                    # Measure latency before execution
                    await self._monitor_latency(place_order_fn, route.exchange)

                    # Execute on this exchange
                    slice_obj = ExecutionSlice(
                        slice_id=self._slice_id_counter,
                        timestamp=int(time.time() * 1000),
                        side=self.side,
                        amount=slice_amount,
                        price=route.price,
                    )

                    success, filled, avg_price, order_id = await self._execute_on_exchange(
                        place_order_fn, route.exchange, slice_amount, route.price,
                    )

                    slice_obj.order_id = order_id
                    if success and filled > 0:
                        slice_obj.filled_amount = filled
                        slice_obj.avg_fill_price = avg_price
                        slice_obj.status = "filled"
                        self._total_filled += filled
                        self._total_cost += filled * (avg_price or 0)
                        remaining -= filled
                    else:
                        slice_obj.status = "failed"
                        slice_obj.error = f"Execution failed on {route.exchange}"
                        self.errors.append(f"Split slice {self._slice_id_counter} failed on {route.exchange}: {slice_obj.error}")

                    self.slices.append(slice_obj)
                    self._slice_id_counter += 1

            else:
                # Single route: pick the best exchange
                best_route = self._select_route(scored_routes)
                if best_route is None:
                    self.errors.append("No valid route selected")
                    break

                # Calculate slice size (adaptive based on remaining)
                slice_amount = min(remaining * 0.25, remaining)
                slice_amount = max(slice_amount, remaining * 0.02)  # Min 2%
                slice_amount = min(slice_amount, remaining)

                if slice_amount <= 0:
                    break

                # Measure latency
                await self._monitor_latency(place_order_fn, best_route.exchange)

                # Execute on the best exchange
                slice_obj = ExecutionSlice(
                    slice_id=self._slice_id_counter,
                    timestamp=int(time.time() * 1000),
                    side=self.side,
                    amount=slice_amount,
                    price=best_route.price,
                )

                success, filled, avg_price, order_id = await self._execute_on_exchange(
                    place_order_fn, best_route.exchange, slice_amount, best_route.price,
                )

                slice_obj.order_id = order_id
                if success and filled > 0:
                    slice_obj.filled_amount = filled
                    slice_obj.avg_fill_price = avg_price
                    slice_obj.status = "filled"
                    self._total_filled += filled
                    self._total_cost += filled * (avg_price or 0)
                    remaining -= filled
                else:
                    slice_obj.status = "failed"
                    slice_obj.error = f"Execution failed on {best_route.exchange}"
                    self.errors.append(f"Slice {self._slice_id_counter} failed on {best_route.exchange}")

                    # Fallback: try next best exchange
                    if self.fallback_enabled:
                        fallback_routes = [r for r in scored_routes if r.exchange != best_route.exchange and r.is_active]
                        for fallback in fallback_routes:
                            if remaining <= 0:
                                break

                            fallback_amount = min(slice_amount, remaining)
                            fb_slice = ExecutionSlice(
                                slice_id=self._slice_id_counter,
                                timestamp=int(time.time() * 1000),
                                side=self.side,
                                amount=fallback_amount,
                                price=fallback.price,
                            )

                            fb_success, fb_filled, fb_avg_price, fb_order_id = await self._execute_on_exchange(
                                place_order_fn, fallback.exchange, fallback_amount, fallback.price,
                            )

                            fb_slice.order_id = fb_order_id
                            if fb_success and fb_filled > 0:
                                fb_slice.filled_amount = fb_filled
                                fb_slice.avg_fill_price = fb_avg_price
                                fb_slice.status = "filled"
                                self._total_filled += fb_filled
                                self._total_cost += fb_filled * (fb_avg_price or 0)
                                remaining -= fb_filled
                                logger.info(f"SOR fallback to {fallback.exchange} succeeded: filled {fb_filled}")
                            else:
                                fb_slice.status = "failed"
                                fb_slice.error = f"Fallback failed on {fallback.exchange}"
                                self.errors.append(f"Fallback slice {self._slice_id_counter} failed on {fallback.exchange}")

                            self.slices.append(fb_slice)
                            self._slice_id_counter += 1

                self.slices.append(slice_obj)
                self._slice_id_counter += 1

            # Adaptive wait between slices
            if remaining > 0:
                await asyncio.sleep(2)

        # Calculate average price
        if self._total_filled > 0:
            self._avg_price = self._total_cost / self._total_filled

        self._end_time = int(time.time() * 1000)
        self.status = ExecutionStatus.COMPLETED if not self.errors else ExecutionStatus.FAILED

        # Log routing summary
        n_exchanges_used = len(set(
            s.order_id for s in self.slices if s.status == "filled" and s.order_id
        ))
        logger.info(
            f"SOR completed: filled {self._total_filled}/{self.total_amount} "
            f"@ avg {self._avg_price} across {n_exchanges_used} exchanges "
            f"in {time.time() - start_time:.1f}s"
        )

        return self._build_report()


def create_execution_algorithm(
    algorithm_type: str,
    symbol: str,
    side: str,
    total_amount: float,
    **kwargs,
) -> ExecutionAlgorithm:
    """
    Factory function to create execution algorithms.

    Args:
        algorithm_type: "twap", "vwap", "iceberg", "adaptive", or "sor"
        symbol: Trading pair
        side: "buy" or "sell"
        total_amount: Total amount to execute
        **kwargs: Algorithm-specific parameters

    Returns:
        ExecutionAlgorithm instance

    Raises:
        ValueError: If algorithm_type is not supported
    """
    algorithm_map = {
        "twap": TWAPAlgorithm,
        "vwap": VWAPAlgorithm,
        "iceberg": IcebergAlgorithm,
        "adaptive": AdaptiveAlgorithm,
        "sor": SORAlgorithm,
    }

    algo_class = algorithm_map.get(algorithm_type.lower())
    if algo_class is None:
        raise ValueError(
            f"Unsupported execution algorithm: {algorithm_type}. "
            f"Supported: {list(algorithm_map.keys())}"
        )

    return algo_class(symbol, side, total_amount, **kwargs)
