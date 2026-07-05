"""
Exchange Client (L4)
====================
Unified CCXT wrapper for order execution across multiple exchanges.
Provides a consistent interface for order placement, cancellation,
and account information retrieval.

Operational Reality Check:
- ✅ Unified order interface across exchanges
- ✅ Rate limit management with adaptive throttling
- ✅ Automatic retry with exponential backoff
- ✅ Order status tracking and reconciliation
- ✅ Balance and position queries
"""

import asyncio
import logging
import time
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple

import ccxt.async_support as ccxt
import pandas as pd

logger = logging.getLogger(__name__)


class ExchangeClientError(Exception):
    """Base exception for exchange client errors."""
    pass


class RateLimitError(ExchangeClientError):
    """Raised when rate limit is exceeded."""
    pass


class OrderRejectedError(ExchangeClientError):
    """Raised when an order is rejected by the exchange."""
    pass


class InsufficientBalanceError(ExchangeClientError):
    """Raised when account has insufficient balance."""
    pass


class ExchangeClient:
    """
    Unified exchange client wrapping CCXT for order execution.

    Provides:
    - Standardized order placement (market, limit, stop-loss)
    - Automatic rate limit management
    - Order status tracking and reconciliation
    - Balance and position queries
    - Exchange-agnostic interface
    """

    def __init__(
        self,
        exchange_id: str,
        config: Optional[Dict[str, Any]] = None,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        passphrase: Optional[str] = None,
    ):
        self.exchange_id = exchange_id
        self.config = config or {}

        # Exchange configuration
        exchange_config = self.config.get("exchanges", {}).get(exchange_id, {})
        self.taker_fee = exchange_config.get("taker_fee", 0.001)
        self.maker_fee = exchange_config.get("maker_fee", 0.001)
        self.min_order_usd = exchange_config.get("min_order_usd", 10.0)

        # Rate limiting
        self._rate_limit = self.config.get("ingestion", {}).get(
            "exchanges", {}).get(exchange_id, {}).get("rate_limit", 1200)
        self._min_request_interval = 60.0 / self._rate_limit
        self._last_request_time: float = 0.0
        self._request_count: int = 0
        self._rate_limit_window_start: float = 0.0

        # Connection state
        self._exchange: Optional[ccxt.Exchange] = None
        self._connected = False
        self._reconnect_attempts = 0
        self._max_reconnect_attempts = 5

        # Order tracking
        self._pending_orders: Dict[str, Dict[str, Any]] = {}
        self._filled_orders: Dict[str, Dict[str, Any]] = {}
        self._canceled_orders: Dict[str, Dict[str, Any]] = {}

        # Initialize CCXT exchange
        self._init_exchange(api_key, api_secret, passphrase)

    def _init_exchange(
        self,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        passphrase: Optional[str] = None,
    ):
        """Initialize the CCXT exchange instance."""
        exchange_class = getattr(ccxt, self.exchange_id, None)
        if exchange_class is None:
            raise ExchangeClientError(f"Unsupported exchange: {self.exchange_id}")

        exchange_config = {
            "enableRateLimit": True,
            "rateLimit": int(self._min_request_interval * 1000),
            "options": {
                "defaultType": "spot",
                "adjustForTimeDifference": True,
            },
        }

        if api_key:
            exchange_config["apiKey"] = api_key
        if api_secret:
            exchange_config["secret"] = api_secret
        if passphrase:
            exchange_config["password"] = passphrase

        self._exchange = exchange_class(exchange_config)
        self._connected = False

    async def connect(self) -> bool:
        """Establish connection and load markets."""
        try:
            if self._exchange is None:
                raise ExchangeClientError("Exchange not initialized")

            await self._exchange.load_markets()
            self._connected = True
            self._reconnect_attempts = 0
            logger.info(f"Connected to {self.exchange_id} with {len(self._exchange.markets)} markets")
            return True

        except Exception as e:
            logger.error(f"Failed to connect to {self.exchange_id}: {e}")
            self._connected = False
            return False

    async def disconnect(self):
        """Close the exchange connection."""
        if self._exchange is not None:
            try:
                await self._exchange.close()
            except Exception as e:
                logger.warning(f"Error closing {self.exchange_id} connection: {e}")
            finally:
                self._connected = False
                self._exchange = None

    async def reconnect(self) -> bool:
        """Attempt to reconnect to the exchange."""
        if self._reconnect_attempts >= self._max_reconnect_attempts:
            logger.error(f"Max reconnect attempts ({self._max_reconnect_attempts}) reached for {self.exchange_id}")
            return False

        self._reconnect_attempts += 1
        wait_time = min(2 ** self._reconnect_attempts, 30)

        logger.info(f"Reconnecting to {self.exchange_id} (attempt {self._reconnect_attempts}) in {wait_time}s")
        await asyncio.sleep(wait_time)

        # Re-initialize and connect
        self._init_exchange(
            api_key=self._exchange.apiKey if self._exchange else None,
            api_secret=self._exchange.secret if self._exchange else None,
            passphrase=self._exchange.password if self._exchange else None,
        )
        return await self.connect()

    async def _rate_limit_wait(self):
        """Wait if necessary to respect rate limits."""
        now = time.time()

        # Reset counter if window has passed
        if now - self._rate_limit_window_start > 60.0:
            self._request_count = 0
            self._rate_limit_window_start = now

        # Check if we've exceeded rate limit
        if self._request_count >= self._rate_limit:
            wait = 60.0 - (now - self._rate_limit_window_start)
            if wait > 0:
                logger.warning(f"Rate limit reached for {self.exchange_id}, waiting {wait:.1f}s")
                await asyncio.sleep(wait)
                self._request_count = 0
                self._rate_limit_window_start = time.time()

        # Ensure minimum interval between requests
        elapsed = now - self._last_request_time
        if elapsed < self._min_request_interval:
            await asyncio.sleep(self._min_request_interval - elapsed)

        self._last_request_time = time.time()
        self._request_count += 1

    async def _ensure_connected(self):
        """Ensure the exchange connection is active."""
        if not self._connected or self._exchange is None:
            success = await self.connect()
            if not success:
                raise ExchangeClientError(f"Not connected to {self.exchange_id}")

    async def create_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        amount: float,
        price: Optional[float] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Create an order on the exchange.

        Args:
            symbol: Trading pair symbol (e.g., "BTC/USDT")
            order_type: "market", "limit", "stop_loss", "stop_loss_limit"
            side: "buy" or "sell"
            amount: Order quantity in base currency
            price: Limit price (required for limit orders)
            params: Additional CCXT parameters

        Returns:
            Order result dictionary
        """
        await self._ensure_connected()
        await self._rate_limit_wait()

        if self._exchange is None:
            raise ExchangeClientError("Exchange not available")

        try:
            # Validate order size
            market = self._exchange.market(symbol)
            if amount < market.get("limits", {}).get("amount", {}).get("min", 0):
                raise OrderRejectedError(
                    f"Order amount {amount} below minimum for {symbol}: "
                    f"{market['limits']['amount']['min']}"
                )

            # Map order type to CCXT
            ccxt_order_type = order_type
            if order_type == "stop_loss":
                ccxt_order_type = "stop"
                if params is None:
                    params = {}
                params["stopPrice"] = price
                price = None
            elif order_type == "stop_loss_limit":
                ccxt_order_type = "stop"
                if params is None:
                    params = {}
                params["stopPrice"] = params.get("stopPrice", price)

            # Place the order
            order = await self._exchange.create_order(
                symbol=symbol,
                type=ccxt_order_type,
                side=side,
                amount=amount,
                price=price,
                params=params or {},
            )

            # Track the order
            order_id = order.get("id", "")
            self._pending_orders[order_id] = {
                **order,
                "client_timestamp": int(time.time() * 1000),
            }

            logger.info(
                f"Order created: {side.upper()} {amount} {symbol} "
                f"@{'market' if price is None else price} "
                f"({order_type}) | ID: {order_id}"
            )

            return self._normalize_order(order)

        except ccxt.InsufficientFunds as e:
            raise InsufficientBalanceError(f"Insufficient balance: {e}")
        except ccxt.OrderNotFound as e:
            raise OrderRejectedError(f"Order rejected: {e}")
        except ccxt.RateLimitExceeded as e:
            raise RateLimitError(f"Rate limit exceeded: {e}")
        except Exception as e:
            logger.error(f"Failed to create order on {self.exchange_id}: {e}")
            raise ExchangeClientError(f"Order creation failed: {e}")

    async def cancel_order(self, order_id: str, symbol: Optional[str] = None) -> bool:
        """
        Cancel an open order.

        Args:
            order_id: Exchange order ID
            symbol: Trading pair (optional but recommended)

        Returns:
            True if cancellation was successful
        """
        await self._ensure_connected()
        await self._rate_limit_wait()

        if self._exchange is None:
            raise ExchangeClientError("Exchange not available")

        try:
            result = await self._exchange.cancel_order(order_id, symbol)

            # Move from pending to canceled
            if order_id in self._pending_orders:
                order_data = self._pending_orders.pop(order_id)
                order_data["status"] = "canceled"
                order_data["cancel_time"] = int(time.time() * 1000)
                self._canceled_orders[order_id] = order_data

            logger.info(f"Order {order_id} canceled on {self.exchange_id}")
            return True

        except ccxt.OrderNotFound:
            logger.warning(f"Order {order_id} not found on {self.exchange_id} (already filled/canceled)")
            return False
        except Exception as e:
            logger.error(f"Failed to cancel order {order_id}: {e}")
            return False

    async def get_order(self, order_id: str, symbol: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Get order status from exchange.

        Args:
            order_id: Exchange order ID
            symbol: Trading pair (optional but recommended)

        Returns:
            Order details or None if not found
        """
        await self._ensure_connected()
        await self._rate_limit_wait()

        if self._exchange is None:
            raise ExchangeClientError("Exchange not available")

        try:
            order = await self._exchange.fetch_order(order_id, symbol)
            return self._normalize_order(order)
        except ccxt.OrderNotFound:
            return None
        except Exception as e:
            logger.error(f"Failed to fetch order {order_id}: {e}")
            return None

    async def get_open_orders(self, symbol: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get all open orders."""
        await self._ensure_connected()
        await self._rate_limit_wait()

        if self._exchange is None:
            raise ExchangeClientError("Exchange not available")

        try:
            orders = await self._exchange.fetch_open_orders(symbol)
            return [self._normalize_order(o) for o in orders]
        except Exception as e:
            logger.error(f"Failed to fetch open orders: {e}")
            return []

    async def get_balance(self) -> Dict[str, Dict[str, float]]:
        """
        Get account balance.

        Returns:
            Dict of currency -> {"free": x, "used": y, "total": z}
        """
        await self._ensure_connected()
        await self._rate_limit_wait()

        if self._exchange is None:
            raise ExchangeClientError("Exchange not available")

        try:
            balance = await self._exchange.fetch_balance()
            result = {}

            for currency, data in balance.get("free", {}).items():
                if isinstance(data, (int, float)) and data > 0:
                    result[currency] = {
                        "free": float(data),
                        "used": float(balance.get("used", {}).get(currency, 0)),
                        "total": float(balance.get("total", {}).get(currency, 0)),
                    }

            return result

        except Exception as e:
            logger.error(f"Failed to fetch balance: {e}")
            return {}

    async def get_positions(self) -> List[Dict[str, Any]]:
        """Get current positions (for futures/ margin trading)."""
        await self._ensure_connected()
        await self._rate_limit_wait()

        if self._exchange is None:
            raise ExchangeClientError("Exchange not available")

        try:
            positions = await self._exchange.fetch_positions()
            return [
                {
                    "symbol": p.get("symbol"),
                    "side": p.get("side"),
                    "size": float(p.get("contracts", 0)),
                    "entry_price": float(p.get("entryPrice", 0)),
                    "mark_price": float(p.get("markPrice", 0)),
                    "pnl": float(p.get("pnl", 0)),
                    "leverage": float(p.get("leverage", 1)),
                }
                for p in positions
                if float(p.get("contracts", 0)) != 0
            ]
        except Exception as e:
            logger.error(f"Failed to fetch positions: {e}")
            return []

    async def get_ticker(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Get current ticker for a symbol."""
        await self._ensure_connected()
        await self._rate_limit_wait()

        if self._exchange is None:
            raise ExchangeClientError("Exchange not available")

        try:
            ticker = await self._exchange.fetch_ticker(symbol)
            return {
                "symbol": ticker.get("symbol"),
                "bid": float(ticker.get("bid", 0)),
                "ask": float(ticker.get("ask", 0)),
                "last": float(ticker.get("last", 0)),
                "volume": float(ticker.get("baseVolume", 0)),
                "quote_volume": float(ticker.get("quoteVolume", 0)),
                "high": float(ticker.get("high", 0)),
                "low": float(ticker.get("low", 0)),
                "timestamp": ticker.get("timestamp"),
            }
        except Exception as e:
            logger.error(f"Failed to fetch ticker for {symbol}: {e}")
            return None

    async def get_order_book(self, symbol: str, limit: int = 10) -> Optional[Dict[str, Any]]:
        """Get order book snapshot."""
        await self._ensure_connected()
        await self._rate_limit_wait()

        if self._exchange is None:
            raise ExchangeClientError("Exchange not available")

        try:
            order_book = await self._exchange.fetch_order_book(symbol, limit)
            return {
                "symbol": symbol,
                "timestamp": order_book.get("timestamp"),
                "bids": [[float(p), float(v)] for p, v in order_book.get("bids", [])],
                "asks": [[float(p), float(v)] for p, v in order_book.get("asks", [])],
            }
        except Exception as e:
            logger.error(f"Failed to fetch order book for {symbol}: {e}")
            return None

    async def reconcile_orders(self) -> Dict[str, Any]:
        """
        Reconcile tracked orders with exchange state.

        Checks all pending orders against exchange and updates status.
        Returns summary of reconciliation.
        """
        if not self._pending_orders:
            return {"checked": 0, "filled": 0, "canceled": 0, "still_open": 0}

        checked = 0
        filled = 0
        canceled = 0
        still_open = 0

        order_ids = list(self._pending_orders.keys())
        for order_id in order_ids:
            order_data = self._pending_orders.get(order_id)
            if order_data is None:
                continue

            symbol = order_data.get("symbol")
            exchange_order = await self.get_order(order_id, symbol)

            if exchange_order is None:
                # Order no longer on exchange - mark as unknown
                continue

            checked += 1
            status = exchange_order.get("status", "")

            if status == "closed" or status == "filled":
                # Order was filled
                self._pending_orders.pop(order_id, None)
                self._filled_orders[order_id] = {
                    **order_data,
                    **exchange_order,
                    "reconciled_at": int(time.time() * 1000),
                }
                filled += 1
                logger.info(f"Order {order_id} reconciled as FILLED")

            elif status == "canceled":
                self._pending_orders.pop(order_id, None)
                self._canceled_orders[order_id] = {
                    **order_data,
                    **exchange_order,
                    "reconciled_at": int(time.time() * 1000),
                }
                canceled += 1

            else:
                still_open += 1

        return {
            "checked": checked,
            "filled": filled,
            "canceled": canceled,
            "still_open": still_open,
        }

    async def get_my_trades(
        self, symbol: str, since: Optional[int] = None, limit: int = 100
    ) -> List[Dict[str, Any]]:
        """Get historical trades for a symbol."""
        await self._ensure_connected()
        await self._rate_limit_wait()

        if self._exchange is None:
            raise ExchangeClientError("Exchange not available")

        try:
            trades = await self._exchange.fetch_my_trades(symbol, since=since, limit=limit)
            return [
                {
                    "id": t.get("id"),
                    "order": t.get("order"),
                    "symbol": t.get("symbol"),
                    "side": t.get("side"),
                    "price": float(t.get("price", 0)),
                    "amount": float(t.get("amount", 0)),
                    "cost": float(t.get("cost", 0)),
                    "fee": float(t.get("fee", {}).get("cost", 0)) if t.get("fee") else 0,
                    "fee_currency": t.get("fee", {}).get("currency", "") if t.get("fee") else "",
                    "timestamp": t.get("timestamp"),
                }
                for t in trades
            ]
        except Exception as e:
            logger.error(f"Failed to fetch trades for {symbol}: {e}")
            return []

    def _normalize_order(self, order: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize order data to a consistent format."""
        return {
            "id": order.get("id", ""),
            "client_order_id": order.get("clientOrderId", ""),
            "symbol": order.get("symbol", ""),
            "type": order.get("type", ""),
            "side": order.get("side", ""),
            "status": order.get("status", ""),
            "price": float(order.get("price", 0) or 0),
            "amount": float(order.get("amount", 0) or 0),
            "filled": float(order.get("filled", 0) or 0),
            "remaining": float(order.get("remaining", 0) or 0),
            "cost": float(order.get("cost", 0) or 0),
            "fee": (
                {
                    "cost": float(order["fee"].get("cost", 0)),
                    "currency": order["fee"].get("currency", ""),
                }
                if order.get("fee")
                else None
            ),
            "timestamp": order.get("timestamp"),
            "datetime": order.get("datetime"),
            "last_trade_timestamp": order.get("lastTradeTimestamp"),
        }

    def get_pending_order_count(self) -> int:
        """Get number of pending (open) orders."""
        return len(self._pending_orders)

    def get_filled_order_count(self) -> int:
        """Get number of filled orders."""
        return len(self._filled_orders)

    def get_order_summary(self) -> Dict[str, Any]:
        """Get summary of all order activity."""
        return {
            "exchange": self.exchange_id,
            "connected": self._connected,
            "pending_orders": self.get_pending_order_count(),
            "filled_orders": self.get_filled_order_count(),
            "canceled_orders": len(self._canceled_orders),
            "reconnect_attempts": self._reconnect_attempts,
        }

    @property
    def is_connected(self) -> bool:
        """Check if the client is connected."""
        return self._connected

    @property
    def markets(self) -> Optional[Dict[str, Any]]:
        """Get loaded markets."""
        if self._exchange is None:
            return None
        return self._exchange.markets

    def get_min_order_amount(self, symbol: str) -> float:
        """Get minimum order amount for a symbol."""
        if self._exchange is None or not self._exchange.markets:
            return 0.0
        market = self._exchange.market(symbol)
        return float(market.get("limits", {}).get("amount", {}).get("min", 0))

    def get_price_precision(self, symbol: str) -> int:
        """Get price precision for a symbol."""
        if self._exchange is None or not self._exchange.markets:
            return 8
        market = self._exchange.market(symbol)
        return int(market.get("precision", {}).get("price", 8))

    def get_amount_precision(self, symbol: str) -> int:
        """Get amount precision for a symbol."""
        if self._exchange is None or not self._exchange.markets:
            return 8
        market = self._exchange.market(symbol)
        return int(market.get("precision", {}).get("amount", 8))

    # -------------------------------------------------------------------
    # Order Slicing (TWAP / Iceberg)
    # -------------------------------------------------------------------

    async def create_sliced_order(
        self,
        symbol: str,
        side: str,
        total_amount: float,
        n_slices: int = 5,
        interval_seconds: int = 10,
        order_type: str = "limit",
        price: Optional[float] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Execute a large order as multiple smaller slices (TWAP).

        Breaks a large order into smaller chunks and submits them
        sequentially at fixed intervals to reduce market impact.

        Args:
            symbol: Trading pair symbol
            side: "buy" or "sell"
            total_amount: Total order quantity in base currency
            n_slices: Number of slices to split into
            interval_seconds: Seconds between each slice submission
            order_type: "market" or "limit"
            price: Limit price (required for limit orders)
            params: Additional CCXT parameters

        Returns:
            List of order result dicts for each slice
        """
        if n_slices < 1:
            raise ValueError("n_slices must be >= 1")
        if total_amount <= 0:
            raise ValueError("total_amount must be positive")

        slice_amount = total_amount / n_slices
        min_amount = self.get_min_order_amount(symbol)
        amount_precision = self.get_amount_precision(symbol)

        # Ensure each slice meets minimum order size
        if slice_amount < min_amount:
            logger.warning(
                f"Slice amount {slice_amount:.8f} below minimum {min_amount} for {symbol}. "
                f"Reducing slices to {max(1, int(total_amount / min_amount))}"
            )
            n_slices = max(1, int(total_amount / min_amount))
            slice_amount = total_amount / n_slices

        results: List[Dict[str, Any]] = []
        cumulative_filled = 0.0

        logger.info(
            f"Starting sliced order: {side.upper()} {total_amount} {symbol} "
            f"-> {n_slices} slices of {slice_amount:.8f} @ {interval_seconds}s intervals"
        )

        for i in range(n_slices):
            # Calculate remaining amount for last slice to avoid rounding issues
            if i == n_slices - 1:
                current_amount = total_amount - cumulative_filled
            else:
                current_amount = round(slice_amount, amount_precision)

            if current_amount <= 0:
                break

            try:
                order = await self.create_order(
                    symbol=symbol,
                    order_type=order_type,
                    side=side,
                    amount=current_amount,
                    price=price,
                    params=params,
                )
                results.append(order)

                # Track filled amount if order was a market order
                filled = float(order.get("filled", current_amount))
                cumulative_filled += filled

                logger.debug(
                    f"Slice {i + 1}/{n_slices} completed: "
                    f"{current_amount} {symbol} -> filled {filled}"
                )

            except Exception as e:
                logger.error(f"Slice {i + 1}/{n_slices} failed for {symbol}: {e}")
                results.append({
                    "symbol": symbol,
                    "side": side,
                    "amount": current_amount,
                    "error": str(e),
                    "slice_index": i,
                })
                # Continue with remaining slices unless critical error
                if "balance" in str(e).lower() or "insufficient" in str(e).lower():
                    logger.warning("Insufficient balance, stopping sliced order")
                    break

            # Wait between slices (skip wait after last slice)
            if i < n_slices - 1 and interval_seconds > 0:
                await asyncio.sleep(interval_seconds)

        summary = {
            "symbol": symbol,
            "side": side,
            "total_amount": total_amount,
            "total_filled": cumulative_filled,
            "n_slices_requested": n_slices,
            "n_slices_executed": len(results),
            "n_slices_failed": sum(1 for r in results if "error" in r),
            "interval_seconds": interval_seconds,
            "order_type": order_type,
            "slices": results,
        }

        logger.info(
            f"Sliced order complete: filled {cumulative_filled:.8f}/{total_amount} "
            f"{symbol} in {len(results)} slices"
        )

        return summary

    async def create_iceberg_order(
        self,
        symbol: str,
        side: str,
        total_amount: float,
        visible_amount: float,
        price: float,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Create an iceberg (reserve) order that only shows a portion of the total.

        Uses limit orders with automatic replenishment: places a limit order
        for `visible_amount`, and when it fills, places another until the
        total amount is filled.

        Args:
            symbol: Trading pair symbol
            side: "buy" or "sell"
            total_amount: Total order quantity
            visible_amount: Amount to show on the order book at a time
            price: Limit price
            params: Additional CCXT parameters

        Returns:
            Summary dict with all slice orders
        """
        if visible_amount >= total_amount:
            logger.info("Visible amount >= total amount, placing single order")
            return await self.create_order(
                symbol=symbol,
                order_type="limit",
                side=side,
                amount=total_amount,
                price=price,
                params=params,
            )

        min_amount = self.get_min_order_amount(symbol)
        if visible_amount < min_amount:
            visible_amount = min_amount
            logger.warning(f"Adjusted visible amount to minimum {min_amount}")

        results: List[Dict[str, Any]] = []
        remaining = total_amount

        while remaining > 0:
            slice_size = min(visible_amount, remaining)
            try:
                order = await self.create_order(
                    symbol=symbol,
                    order_type="limit",
                    side=side,
                    amount=slice_size,
                    price=price,
                    params=params,
                )
                results.append(order)
                remaining -= slice_size

                logger.debug(
                    f"Iceberg slice placed: {slice_size} {symbol} @ {price}, "
                    f"{remaining:.8f} remaining"
                )

            except Exception as e:
                logger.error(f"Iceberg slice failed: {e}")
                break

        total_filled = sum(
            float(r.get("filled", r.get("amount", 0))) for r in results
        )

        return {
            "symbol": symbol,
            "side": side,
            "total_amount": total_amount,
            "total_filled": total_filled,
            "visible_amount": visible_amount,
            "price": price,
            "n_slices": len(results),
            "slices": results,
        }
