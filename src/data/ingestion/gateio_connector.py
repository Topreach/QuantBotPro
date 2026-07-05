"""
Gate.io Exchange Connector
===========================
Real-time and historical data connector for Gate.io exchange.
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


class GateIOConnector(BaseConnector):
    """
    Gate.io exchange connector implementation.
    
    Supports:
    - Real-time ticker via WebSocket
    - Real-time order book via WebSocket
    - Real-time kline via WebSocket
    - Historical OHLCV via REST API
    - Order placement and management via REST API
    
    Note: Gate.io uses underscore separator (BTC_USDT).
    """

    def __init__(
        self,
        api_key: str = "",
        api_secret: str = "",
        testnet: bool = False,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__("gateio", api_key, api_secret, testnet, config)

        # Endpoints
        self.ws_endpoint = self.config.get(
            "ws_endpoint", "wss://ws.gateio.ws/v4"
        )
        self.rest_endpoint = self.config.get(
            "rest_endpoint", "https://api.gateio.ws"
        )

        # Connection state
        self._ws_connection = None
        self._http_session: Optional[aiohttp.ClientSession] = None
        self._subscribed_streams: set = set()
        self._ping_task: Optional[asyncio.Task] = None

        # Rate limiting
        self._last_request_time = 0.0

    async def connect(self) -> bool:
        """Establish WebSocket connection to Gate.io."""
        try:
            connector = aiohttp.TCPConnector(
                use_dns_cache=True,
                ttl_dns_cache=300,
                resolver=aiohttp.ThreadedResolver(),
            )
            self._http_session = aiohttp.ClientSession(connector=connector)
            self._ws_connection = await websockets.connect(self.ws_endpoint)
            logger.info("Connected to Gate.io WebSocket")

            # Start ping task
            self._ping_task = asyncio.create_task(self._ping_loop())

            return True
        except Exception as e:
            logger.error(f"Failed to connect to Gate.io: {e}")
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
            logger.info("Disconnected from Gate.io")
            return True
        except Exception as e:
            logger.error(f"Error disconnecting from Gate.io: {e}")
            return False

    async def _ping_loop(self):
        """Send periodic ping to keep WebSocket alive."""
        while self._running:
            try:
                await asyncio.sleep(15)
                if self._ws_connection:
                    ping_msg = json.dumps({"time": int(time.time()), "channel": "spot.ping"})
                    await self._ws_connection.send(ping_msg)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Gate.io ping error: {e}")

    async def subscribe_ticker(self, symbol: str) -> bool:
        """Subscribe to real-time ticker updates."""
        gate_symbol = self._normalize_symbol(symbol)
        channel = "spot.tickers"
        payload = [gate_symbol]
        return await self._subscribe(channel, payload)

    async def subscribe_orderbook(self, symbol: str, depth: int = 10) -> bool:
        """Subscribe to real-time order book updates."""
        gate_symbol = self._normalize_symbol(symbol)
        channel = "spot.order_book"
        payload = [gate_symbol, str(depth), "100ms"]
        return await self._subscribe(channel, payload)

    async def subscribe_ohlcv(self, symbol: str, timeframe: str = "1m") -> bool:
        """Subscribe to real-time kline updates."""
        gate_symbol = self._normalize_symbol(symbol)
        channel = "spot.candlesticks"
        payload = [gate_symbol, timeframe]
        return await self._subscribe(channel, payload)

    async def _subscribe(self, channel: str, payload: list) -> bool:
        """Send subscription message to WebSocket."""
        topic_key = f"{channel}:{':'.join(str(p) for p in payload)}"
        if topic_key in self._subscribed_streams:
            return True

        subscribe_msg = {
            "time": int(time.time()),
            "channel": channel,
            "event": "subscribe",
            "payload": payload,
        }

        try:
            await self._ws_connection.send(json.dumps(subscribe_msg))
            self._subscribed_streams.add(topic_key)
            logger.debug(f"Subscribed to {channel} for {payload}")
            return True
        except Exception as e:
            logger.error(f"Failed to subscribe to {channel}: {e}")
            return False

    async def _unsubscribe(self, channel: str, payload: list) -> bool:
        """Send unsubscription message to WebSocket."""
        topic_key = f"{channel}:{':'.join(str(p) for p in payload)}"
        unsubscribe_msg = {
            "time": int(time.time()),
            "channel": channel,
            "event": "unsubscribe",
            "payload": payload,
        }

        try:
            await self._ws_connection.send(json.dumps(unsubscribe_msg))
            self._subscribed_streams.discard(topic_key)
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
                event = data.get("event", "")
                result = data.get("result", {})

                if event == "pong":
                    continue

                if channel == "spot.tickers":
                    tick = self._parse_ticker(result)
                    if self.callbacks.on_tick:
                        await self._safe_callback(self.callbacks.on_tick, tick)

                elif channel == "spot.order_book":
                    orderbook = self._parse_orderbook(result)
                    if self.callbacks.on_orderbook:
                        await self._safe_callback(self.callbacks.on_orderbook, orderbook)

                elif channel == "spot.candlesticks":
                    ohlcv = self._parse_ohlcv(result)
                    if self.callbacks.on_ohlcv:
                        await self._safe_callback(self.callbacks.on_ohlcv, ohlcv)

            except websockets.exceptions.ConnectionClosed:
                logger.warning("Gate.io WebSocket connection closed, reconnecting...")
                await self._reconnect()
            except Exception as e:
                logger.error(f"Error in Gate.io WebSocket listener: {e}")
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
        for topic_key in list(self._subscribed_streams):
            parts = topic_key.split(":", 1)
            if len(parts) == 2:
                channel = parts[0]
                payload = parts[1].split(":")
                await self._subscribe(channel, payload)

    def _parse_ticker(self, data: dict) -> Tick:
        """Parse Gate.io ticker data into unified Tick format."""
        symbol = self._denormalize_symbol(data.get("currency_pair", ""))

        return Tick(
            symbol=symbol,
            exchange="gateio",
            timestamp=int(data.get("time", time.time() * 1000)),
            bid=float(data.get("highest_bid", 0)),
            ask=float(data.get("lowest_ask", 0)),
            last_price=float(data.get("last", 0)),
            volume=float(data.get("base_volume", 0)),
            bid_size=float(data.get("highest_bid_size", 0)),
            ask_size=float(data.get("lowest_ask_size", 0)),
        )

    def _parse_orderbook(self, data: dict) -> OrderBook:
        """Parse Gate.io orderbook data into unified OrderBook format."""
        symbol = self._denormalize_symbol(data.get("s", ""))

        bids = [
            OrderBookLevel(price=float(level.get("p", 0)), size=float(level.get("s", 0)))
            for level in data.get("bids", [])
        ]
        asks = [
            OrderBookLevel(price=float(level.get("p", 0)), size=float(level.get("s", 0)))
            for level in data.get("asks", [])
        ]

        return OrderBook(
            symbol=symbol,
            exchange="gateio",
            timestamp=int(data.get("t", time.time() * 1000)),
            bids=bids,
            asks=asks,
        )

    def _parse_ohlcv(self, data: dict) -> OHLCV:
        """Parse Gate.io kline data into unified OHLCV format."""
        symbol = self._denormalize_symbol(data.get("s", ""))

        # Gate.io candlestick: t, v, o, c, h, l (time, volume, open, close, high, low)
        if isinstance(data, dict):
            return OHLCV(
                symbol=symbol,
                exchange="gateio",
                timestamp=int(data.get("t", time.time() * 1000)),
                open=float(data.get("o", 0)),
                high=float(data.get("h", 0)),
                low=float(data.get("l", 0)),
                close=float(data.get("c", 0)),
                volume=float(data.get("v", 0)),
            )

        return OHLCV(
            symbol=symbol,
            exchange="gateio",
            timestamp=int(time.time() * 1000),
            open=0, high=0, low=0, close=0, volume=0,
        )

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1m",
        since: Optional[int] = None,
        limit: int = 500,
    ) -> List[OHLCV]:
        """Fetch historical OHLCV data via REST API."""
        gate_symbol = self._normalize_symbol(symbol)
        params = {
            "currency_pair": gate_symbol,
            "interval": timeframe,
            "limit": min(limit, 1000),
        }
        if since:
            params["from"] = since // 1000  # Gate.io uses seconds

        data = await self._rest_request("GET", "/api/v4/spot/candlesticks", params)

        ohlcvs = []
        for candle in data:
            if isinstance(candle, list) and len(candle) >= 6:
                ohlcvs.append(OHLCV(
                    symbol=symbol,
                    exchange="gateio",
                    timestamp=int(candle[0]) * 1000,
                    open=float(candle[5]),
                    high=float(candle[3]),
                    low=float(candle[4]),
                    close=float(candle[2]),
                    volume=float(candle[1]),
                ))

        return ohlcvs

    async def fetch_orderbook(self, symbol: str, depth: int = 10) -> OrderBook:
        """Fetch current order book snapshot via REST API."""
        gate_symbol = self._normalize_symbol(symbol)
        params = {"currency_pair": gate_symbol, "limit": depth}
        data = await self._rest_request("GET", "/api/v4/spot/order_book", params)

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
            exchange="gateio",
            timestamp=int(data.get("t", time.time() * 1000)),
            bids=bids,
            asks=asks,
        )

    async def fetch_ticker(self, symbol: str) -> Tick:
        """Fetch current ticker via REST API."""
        gate_symbol = self._normalize_symbol(symbol)
        params = {"currency_pair": gate_symbol}
        data = await self._rest_request("GET", "/api/v4/spot/tickers", params)

        if isinstance(data, list) and len(data) > 0:
            t = data[0]
            return Tick(
                symbol=symbol,
                exchange="gateio",
                timestamp=int(t.get("time", time.time() * 1000)),
                bid=float(t.get("highest_bid", 0)),
                ask=float(t.get("lowest_ask", 0)),
                last_price=float(t.get("last", 0)),
                volume=float(t.get("base_volume", 0)),
                bid_size=float(t.get("highest_bid_size", 0)),
                ask_size=float(t.get("lowest_ask_size", 0)),
            )

        return Tick(
            symbol=symbol, exchange="gateio",
            timestamp=int(time.time() * 1000),
            bid=0, ask=0, last_price=0, volume=0, bid_size=0, ask_size=0,
        )

    async def get_balance(self) -> Dict[str, float]:
        """Get account balance via signed REST API."""
        data = await self._signed_request("GET", "/api/v4/spot/accounts")

        balances = {}
        for account in data:
            currency = account["currency"]
            available = float(account.get("available", 0))
            locked = float(account.get("locked", 0))
            total = available + locked
            if total > 0:
                balances[currency] = total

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
        gate_symbol = self._normalize_symbol(symbol)
        order_params = {
            "currency_pair": gate_symbol,
            "side": side.lower(),
            "amount": str(quantity),
            "type": order_type.lower(),
        }

        if price and order_type.upper() == "LIMIT":
            order_params["price"] = str(price)
            order_params["time_in_force"] = "gtc"

        if params:
            order_params.update(params)

        return await self._signed_request("POST", "/api/v4/spot/orders", order_params)

    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        """Cancel an order via signed REST API."""
        await self._signed_request("DELETE", f"/api/v4/spot/orders/{order_id}")
        return True

    async def get_order_status(self, order_id: str, symbol: str) -> Dict[str, Any]:
        """Get order status via signed REST API."""
        return await self._signed_request("GET", f"/api/v4/spot/orders/{order_id}")

    async def _rest_request(
        self, method: str, path: str, params: Optional[Dict] = None
    ) -> Any:
        """Make a REST API request with rate limiting."""
        if not self._http_session:
            self._http_session = aiohttp.ClientSession()

        # Rate limiting
        now = time.time()
        if now - self._last_request_time < 0.1:  # Max 10 requests/second
            await asyncio.sleep(0.1 - (now - self._last_request_time))

        url = f"{self.rest_endpoint}{path}"

        async with self._http_session.request(method, url, params=params) as response:
            self._last_request_time = time.time()

            if response.status != 200:
                error_text = await response.text()
                raise Exception(f"Gate.io API error {response.status}: {error_text}")

            return await response.json()

    async def _signed_request(
        self, method: str, path: str, params: Optional[Dict] = None
    ) -> Any:
        """Make a signed REST API request (Gate.io API v4)."""
        if not self.api_key or not self.api_secret:
            raise ValueError("API key and secret required for signed requests")

        query_string = ""
        body = ""
        if method == "GET" and params:
            query_string = urlencode(sorted(params.items()))
        elif method in ("POST", "PUT", "DELETE") and params:
            body = json.dumps(params)

        timestamp = int(time.time())
        sign_str = f"{method}\n{path}\n{query_string}\n{body}\n{timestamp}"
        signature = hmac.new(
            self.api_secret.encode("utf-8"),
            sign_str.encode("utf-8"),
            hashlib.sha512,
        ).hexdigest()

        headers = {
            "KEY": self.api_key,
            "SIGN": signature,
            "Timestamp": str(timestamp),
            "Content-Type": "application/json",
        }

        url = f"{self.rest_endpoint}{path}"

        if not self._http_session:
            self._http_session = aiohttp.ClientSession()

        kwargs = {"headers": headers}
        if method == "GET":
            kwargs["params"] = params
        else:
            kwargs["json"] = params

        async with self._http_session.request(method, url, **kwargs) as response:
            if response.status != 200:
                error_text = await response.text()
                raise Exception(f"Gate.io API error {response.status}: {error_text}")

            return await response.json()

    def _normalize_symbol(self, symbol: str) -> str:
        """Normalize symbol to Gate.io format (e.g., BTC/USDT -> BTC_USDT)."""
        return symbol.replace("/", "_").upper()

    def _denormalize_symbol(self, symbol: str) -> str:
        """Convert Gate.io symbol back to standard format."""
        if "_" in symbol:
            parts = symbol.split("_")
            return f"{parts[0]}/{parts[1]}"
        return symbol
