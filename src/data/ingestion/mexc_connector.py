"""
MEXC Exchange Connector
========================
Real-time and historical data connector for MEXC exchange.
Uses WebSocket for real-time streams and REST API for historical data.
"""

import asyncio
import hashlib
import hmac
import json
import logging
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

import aiohttp
import websockets

from .base_connector import (
    BaseConnector,
    DataCallback,
    OHLCV,
    OrderBook,
    OrderBookLevel,
    Tick,
)

logger = logging.getLogger(__name__)


class MEXCConnector(BaseConnector):
    """
    MEXC exchange connector implementation.
    
    Supports:
    - Real-time ticker via WebSocket
    - Real-time order book via WebSocket
    - Real-time kline via WebSocket
    - Historical OHLCV via REST API
    - Order placement and management via REST API
    
    Note: MEXC API v3 is similar to Binance API.
    """

    def __init__(
        self,
        api_key: str = "",
        api_secret: str = "",
        testnet: bool = False,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__("mexc", api_key, api_secret, testnet, config)

        # Endpoints
        self.ws_endpoint = self.config.get(
            "ws_endpoint", "wss://wbs.mexc.com/ws"
        )
        self.rest_endpoint = self.config.get(
            "rest_endpoint", "https://api.mexc.com"
        )

        # Connection state
        self._ws_connection = None
        self._http_session: Optional[aiohttp.ClientSession] = None
        self._subscribed_streams: set = set()
        self._ping_task: Optional[asyncio.Task] = None

        # Rate limiting
        self._last_request_time = 0.0

    async def connect(self) -> bool:
        """Establish WebSocket connection to MEXC."""
        try:
            connector = aiohttp.TCPConnector(
                use_dns_cache=True,
                ttl_dns_cache=300,
                resolver=aiohttp.ThreadedResolver(),
            )
            self._http_session = aiohttp.ClientSession(connector=connector)
            self._ws_connection = await websockets.connect(self.ws_endpoint)
            logger.info("Connected to MEXC WebSocket")

            # Start ping task
            self._ping_task = asyncio.create_task(self._ping_loop())

            return True
        except Exception as e:
            logger.error(f"Failed to connect to MEXC: {e}")
            return False

    async def disconnect(self) -> bool:
        """Close WebSocket connection."""
        try:
            if self._ping_task:
                self._ping_task.cancel()
                self._ping_task = None
            if self._ws_connection:
                await self._ws_connection.close()
            if self._http_session:
                await self._http_session.close()
            logger.info("Disconnected from MEXC")
            return True
        except Exception as e:
            logger.error(f"Error disconnecting from MEXC: {e}")
            return False

    async def _ping_loop(self):
        """Send periodic ping to keep WebSocket alive."""
        while self._running:
            try:
                await asyncio.sleep(20)
                if self._ws_connection:
                    ping_msg = json.dumps({"method": "PING"})
                    await self._ws_connection.send(ping_msg)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"MEXC ping error: {e}")

    async def subscribe_ticker(self, symbol: str) -> bool:
        """Subscribe to real-time ticker updates."""
        mexc_symbol = self._normalize_symbol(symbol)
        channel = f"spot@public.ticker.v3.api@{mexc_symbol}"
        return await self._subscribe(channel)

    async def subscribe_orderbook(self, symbol: str, depth: int = 10) -> bool:
        """Subscribe to real-time order book updates."""
        mexc_symbol = self._normalize_symbol(symbol)
        channel = f"spot@public.limit.depth.v3.api@{mexc_symbol}"
        return await self._subscribe(channel)

    async def subscribe_ohlcv(self, symbol: str, timeframe: str = "1m") -> bool:
        """Subscribe to real-time kline updates."""
        mexc_symbol = self._normalize_symbol(symbol)
        channel = f"spot@public.kline.v3.api@{mexc_symbol}@{timeframe}"
        return await self._subscribe(channel)

    async def _subscribe(self, channel: str) -> bool:
        """Send subscription message to WebSocket."""
        if channel in self._subscribed_streams:
            return True

        subscribe_msg = {
            "method": "SUBSCRIPTION",
            "params": [channel],
        }

        try:
            await self._ws_connection.send(json.dumps(subscribe_msg))
            self._subscribed_streams.add(channel)
            logger.debug(f"Subscribed to {channel}")
            return True
        except Exception as e:
            logger.error(f"Failed to subscribe to {channel}: {e}")
            return False

    async def _unsubscribe(self, channel: str) -> bool:
        """Send unsubscription message to WebSocket."""
        unsubscribe_msg = {
            "method": "UNSUBSCRIPTION",
            "params": [channel],
        }

        try:
            await self._ws_connection.send(json.dumps(unsubscribe_msg))
            self._subscribed_streams.discard(channel)
            return True
        except Exception as e:
            logger.error(f"Failed to unsubscribe from {channel}: {e}")
            return False

    async def _listen(self):
        """Listen for WebSocket messages and dispatch to callbacks."""
        while self._running:
            try:
                message = await self._ws_connection.recv()
                data = json.loads(message)

                channel = data.get("channel", "")
                symbol = data.get("symbol", "")

                if channel == "pong":
                    continue

                if "ticker" in channel:
                    tick = self._parse_ticker(data)
                    if self.callbacks.on_tick:
                        await self._safe_callback(self.callbacks.on_tick, tick)

                elif "depth" in channel:
                    orderbook = self._parse_orderbook(data)
                    if self.callbacks.on_orderbook:
                        await self._safe_callback(self.callbacks.on_orderbook, orderbook)

                elif "kline" in channel:
                    ohlcv = self._parse_ohlcv(data)
                    if self.callbacks.on_ohlcv:
                        await self._safe_callback(self.callbacks.on_ohlcv, ohlcv)

            except websockets.exceptions.ConnectionClosed:
                logger.warning("MEXC WebSocket connection closed, reconnecting...")
                await self._reconnect()
            except Exception as e:
                logger.error(f"Error in MEXC WebSocket listener: {e}")
                if self.callbacks.on_error:
                    await self._safe_callback(self.callbacks.on_error, e)

    async def _safe_callback(self, callback, data):
        """Safely execute a callback, catching exceptions."""
        try:
            if asyncio.iscoroutinefunction(callback):
                await callback(data)
            else:
                callback(data)
        except Exception as e:
            logger.error(f"Callback error: {e}")

    async def _reconnect(self):
        """Reconnect WebSocket after disconnection."""
        await self.disconnect()
        await asyncio.sleep(1)
        await self.connect()

        # Re-subscribe to all streams
        for channel in list(self._subscribed_streams):
            await self._subscribe(channel)

    def _parse_ticker(self, data: dict) -> Tick:
        """Parse MEXC ticker data into unified Tick format."""
        ticker_data = data.get("data", {})
        symbol = self._denormalize_symbol(ticker_data.get("symbol", ""))

        return Tick(
            symbol=symbol,
            exchange="mexc",
            timestamp=int(ticker_data.get("timestamp", ticker_data.get("t", time.time() * 1000))),
            bid=float(ticker_data.get("bid", ticker_data.get("b", 0))),
            ask=float(ticker_data.get("ask", ticker_data.get("a", 0))),
            last_price=float(ticker_data.get("lastPrice", ticker_data.get("c", 0))),
            volume=float(ticker_data.get("volume", ticker_data.get("v", 0))),
            bid_size=float(ticker_data.get("bidSize", ticker_data.get("bs", 0))),
            ask_size=float(ticker_data.get("askSize", ticker_data.get("as", 0))),
        )

    def _parse_orderbook(self, data: dict) -> OrderBook:
        """Parse MEXC orderbook data into unified OrderBook format."""
        book_data = data.get("data", {})
        symbol = self._denormalize_symbol(book_data.get("symbol", ""))

        bids = [
            OrderBookLevel(price=float(level[0]), size=float(level[1]))
            for level in book_data.get("bids", [])
        ]
        asks = [
            OrderBookLevel(price=float(level[0]), size=float(level[1]))
            for level in book_data.get("asks", [])
        ]

        return OrderBook(
            symbol=symbol,
            exchange="mexc",
            timestamp=int(book_data.get("timestamp", book_data.get("t", time.time() * 1000))),
            bids=bids,
            asks=asks,
        )

    def _parse_ohlcv(self, data: dict) -> OHLCV:
        """Parse MEXC kline data into unified OHLCV format."""
        kline_data = data.get("data", {})
        symbol = self._denormalize_symbol(kline_data.get("symbol", ""))

        return OHLCV(
            symbol=symbol,
            exchange="mexc",
            timestamp=int(kline_data.get("t", time.time() * 1000)),
            open=float(kline_data.get("o", 0)),
            high=float(kline_data.get("h", 0)),
            low=float(kline_data.get("l", 0)),
            close=float(kline_data.get("c", 0)),
            volume=float(kline_data.get("v", 0)),
            trades=int(kline_data.get("n", 0)),
        )

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1m",
        since: Optional[int] = None,
        limit: int = 500,
    ) -> List[OHLCV]:
        """Fetch historical OHLCV data via REST API."""
        mexc_symbol = self._normalize_symbol(symbol)
        params = {
            "symbol": mexc_symbol,
            "interval": timeframe,
            "limit": min(limit, 1000),
        }
        if since:
            params["startTime"] = since

        data = await self._rest_request("GET", "/api/v3/klines", params)

        ohlcvs = []
        for kline in data:
            if isinstance(kline, list) and len(kline) >= 6:
                ohlcvs.append(OHLCV(
                    symbol=symbol,
                    exchange="mexc",
                    timestamp=int(kline[0]),
                    open=float(kline[1]),
                    high=float(kline[2]),
                    low=float(kline[3]),
                    close=float(kline[4]),
                    volume=float(kline[5]),
                    trades=int(kline[8]) if len(kline) > 8 else 0,
                ))

        return ohlcvs

    async def fetch_orderbook(self, symbol: str, depth: int = 10) -> OrderBook:
        """Fetch current order book snapshot via REST API."""
        mexc_symbol = self._normalize_symbol(symbol)
        params = {"symbol": mexc_symbol, "limit": depth}
        data = await self._rest_request("GET", "/api/v3/depth", params)

        bids = [
            OrderBookLevel(price=float(level[0]), size=float(level[1]))
            for level in data.get("bids", [])
        ]
        asks = [
            OrderBookLevel(price=float(level[0]), size=float(level[1]))
            for level in data.get("asks", [])
        ]

        return OrderBook(
            symbol=symbol,
            exchange="mexc",
            timestamp=int(time.time() * 1000),
            bids=bids,
            asks=asks,
        )

    async def fetch_ticker(self, symbol: str) -> Tick:
        """Fetch current ticker via REST API."""
        mexc_symbol = self._normalize_symbol(symbol)
        params = {"symbol": mexc_symbol}
        data = await self._rest_request("GET", "/api/v3/ticker/24hr", params)

        return Tick(
            symbol=symbol,
            exchange="mexc",
            timestamp=data.get("closeTime", int(time.time() * 1000)),
            bid=float(data.get("bidPrice", 0)),
            ask=float(data.get("askPrice", 0)),
            last_price=float(data.get("lastPrice", 0)),
            volume=float(data.get("volume", 0)),
            bid_size=float(data.get("bidQty", 0)),
            ask_size=float(data.get("askQty", 0)),
        )

    async def get_balance(self) -> Dict[str, float]:
        """Get account balance via signed REST API."""
        data = await self._signed_request("GET", "/api/v3/account")

        balances = {}
        for balance in data.get("balances", []):
            free = float(balance["free"])
            locked = float(balance["locked"])
            total = free + locked
            if total > 0:
                balances[balance["asset"]] = total

        return balances

    async def get_positions(self) -> List[Dict[str, Any]]:
        """Get current positions."""
        balances = await self.get_balance()
        return [{"asset": asset, "quantity": qty} for asset, qty in balances.items()]

    async def place_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        quantity: float,
        price: Optional[float] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Place an order via signed REST API."""
        mexc_symbol = self._normalize_symbol(symbol)
        order_params = {
            "symbol": mexc_symbol,
            "side": side.upper(),
            "type": order_type.upper(),
            "quantity": quantity,
        }

        if price and order_type.upper() == "LIMIT":
            order_params["price"] = price
            order_params["timeInForce"] = "GTC"

        if params:
            order_params.update(params)

        return await self._signed_request("POST", "/api/v3/order", order_params)

    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        """Cancel an order via signed REST API."""
        mexc_symbol = self._normalize_symbol(symbol)
        params = {"symbol": mexc_symbol, "orderId": order_id}
        await self._signed_request("DELETE", "/api/v3/order", params)
        return True

    async def get_order_status(self, order_id: str, symbol: str) -> Dict[str, Any]:
        """Get order status via signed REST API."""
        mexc_symbol = self._normalize_symbol(symbol)
        params = {"symbol": mexc_symbol, "orderId": order_id}
        return await self._signed_request("GET", "/api/v3/order", params)

    async def _rest_request(
        self, method: str, path: str, params: Optional[Dict] = None
    ) -> Any:
        """Make a REST API request with rate limiting."""
        if not self._http_session:
            self._http_session = aiohttp.ClientSession()

        # Rate limiting
        now = time.time()
        if now - self._last_request_time < 0.05:  # Max 20 requests/second
            await asyncio.sleep(0.05 - (now - self._last_request_time))

        url = f"{self.rest_endpoint}{path}"

        async with self._http_session.request(method, url, params=params) as response:
            self._last_request_time = time.time()

            if response.status != 200:
                error_text = await response.text()
                raise Exception(f"MEXC API error {response.status}: {error_text}")

            return await response.json()

    async def _signed_request(
        self, method: str, path: str, params: Optional[Dict] = None
    ) -> Any:
        """Make a signed REST API request (MEXC API v3)."""
        if not self.api_key or not self.api_secret:
            raise ValueError("API key and secret required for signed requests")

        params = params or {}
        params["timestamp"] = int(time.time() * 1000)
        params["recvWindow"] = 5000

        # Sign the request
        query_string = urlencode(params)
        signature = hmac.new(
            self.api_secret.encode("utf-8"),
            query_string.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        params["signature"] = signature

        headers = {"X-MEXC-APIKEY": self.api_key}
        url = f"{self.rest_endpoint}{path}"

        if not self._http_session:
            self._http_session = aiohttp.ClientSession()

        async with self._http_session.request(
            method, url, params=params, headers=headers
        ) as response:
            if response.status != 200:
                error_text = await response.text()
                raise Exception(f"MEXC API error {response.status}: {error_text}")

            return await response.json()

    def _normalize_symbol(self, symbol: str) -> str:
        """Normalize symbol to MEXC format (e.g., BTC/USDT -> BTCUSDT)."""
        return symbol.replace("/", "").upper()

    def _denormalize_symbol(self, symbol: str) -> str:
        """Convert MEXC symbol back to standard format."""
        if symbol.endswith("USDT"):
            return f"{symbol[:-4]}/USDT"
        elif symbol.endswith("USDC"):
            return f"{symbol[:-4]}/USDC"
        return symbol
