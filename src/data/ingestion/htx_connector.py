"""
HTX (Huobi) Exchange Connector
===============================
Real-time and historical data connector for HTX (formerly Huobi) exchange.
Uses WebSocket for real-time streams and REST API for historical data.
"""

import asyncio
import hashlib
import hmac
import json
import logging
import time
import base64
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


class HTXConnector(BaseConnector):
    """
    HTX (Huobi) exchange connector implementation.
    
    Supports:
    - Real-time ticker via WebSocket
    - Real-time order book via WebSocket
    - Real-time kline via WebSocket
    - Historical OHLCV via REST API
    - Order placement and management via REST API
    
    Note: HTX uses lowercase symbols (btcusdt).
    """

    def __init__(
        self,
        api_key: str = "",
        api_secret: str = "",
        testnet: bool = False,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__("htx", api_key, api_secret, testnet, config)

        # Endpoints
        self.ws_endpoint = self.config.get(
            "ws_endpoint", "wss://api.huobi.pro/ws"
        )
        self.rest_endpoint = self.config.get(
            "rest_endpoint", "https://api.huobi.pro"
        )

        # Connection state
        self._ws_connection = None
        self._http_session: Optional[aiohttp.ClientSession] = None
        self._subscribed_streams: set = set()
        self._ping_task: Optional[asyncio.Task] = None
        self._req_id_counter = 0

        # Rate limiting
        self._last_request_time = 0.0

    async def connect(self) -> bool:
        """Establish WebSocket connection to HTX."""
        try:
            connector = aiohttp.TCPConnector(
                use_dns_cache=True,
                ttl_dns_cache=300,
                resolver=aiohttp.ThreadedResolver(),
            )
            self._http_session = aiohttp.ClientSession(connector=connector)
            self._ws_connection = await websockets.connect(self.ws_endpoint)
            logger.info("Connected to HTX WebSocket")

            # Start ping task
            self._ping_task = asyncio.create_task(self._ping_loop())

            return True
        except Exception as e:
            logger.error(f"Failed to connect to HTX: {e}")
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
            logger.info("Disconnected from HTX")
            return True
        except Exception as e:
            logger.error(f"Error disconnecting from HTX: {e}")
            return False

    async def _ping_loop(self):
        """Send periodic ping to keep WebSocket alive."""
        while self._running:
            try:
                await asyncio.sleep(15)
                if self._ws_connection:
                    ping_msg = json.dumps({"pong": int(time.time() * 1000)})
                    await self._ws_connection.send(ping_msg)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"HTX ping error: {e}")

    async def subscribe_ticker(self, symbol: str) -> bool:
        """Subscribe to real-time ticker updates."""
        htx_symbol = self._normalize_symbol(symbol)
        self._req_id_counter += 1
        channel = f"market.{htx_symbol}.ticker"
        return await self._subscribe(channel)

    async def subscribe_orderbook(self, symbol: str, depth: int = 10) -> bool:
        """Subscribe to real-time order book updates."""
        htx_symbol = self._normalize_symbol(symbol)
        self._req_id_counter += 1
        channel = f"market.{htx_symbol}.depth.step0"
        return await self._subscribe(channel)

    async def subscribe_ohlcv(self, symbol: str, timeframe: str = "1m") -> bool:
        """Subscribe to real-time kline updates."""
        htx_symbol = self._normalize_symbol(symbol)
        self._req_id_counter += 1
        channel = f"market.{htx_symbol}.kline.{timeframe}"
        return await self._subscribe(channel)

    async def _subscribe(self, channel: str) -> bool:
        """Send subscription message to WebSocket."""
        if channel in self._subscribed_streams:
            return True

        subscribe_msg = {
            "sub": channel,
            "id": str(self._req_id_counter),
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
        self._req_id_counter += 1
        unsubscribe_msg = {
            "unsub": channel,
            "id": str(self._req_id_counter),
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

                channel = data.get("ch", "")
                ping = data.get("ping")

                # Handle ping
                if ping:
                    pong_msg = json.dumps({"pong": ping})
                    await self._ws_connection.send(pong_msg)
                    continue

                if not channel:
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
                logger.warning("HTX WebSocket connection closed, reconnecting...")
                await self._reconnect()
            except Exception as e:
                logger.error(f"Error in HTX WebSocket listener: {e}")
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
        """Parse HTX ticker data into unified Tick format."""
        tick_data = data.get("tick", {})
        channel = data.get("ch", "")
        symbol = self._denormalize_symbol(channel.split(".")[1] if "." in channel else "")

        return Tick(
            symbol=symbol,
            exchange="htx",
            timestamp=tick_data.get("ts", int(time.time() * 1000)),
            bid=float(tick_data.get("bid", [0])[0]) if isinstance(tick_data.get("bid"), list) else float(tick_data.get("bid", 0)),
            ask=float(tick_data.get("ask", [0])[0]) if isinstance(tick_data.get("ask"), list) else float(tick_data.get("ask", 0)),
            last_price=float(tick_data.get("close", 0)),
            volume=float(tick_data.get("vol", 0)),
            bid_size=float(tick_data.get("bidSize", 0)),
            ask_size=float(tick_data.get("askSize", 0)),
        )

    def _parse_orderbook(self, data: dict) -> OrderBook:
        """Parse HTX orderbook data into unified OrderBook format."""
        tick_data = data.get("tick", {})
        channel = data.get("ch", "")
        symbol = self._denormalize_symbol(channel.split(".")[1] if "." in channel else "")

        bids = [
            OrderBookLevel(price=float(level[0]), size=float(level[1]))
            for level in tick_data.get("bids", [])
        ]
        asks = [
            OrderBookLevel(price=float(level[0]), size=float(level[1]))
            for level in tick_data.get("asks", [])
        ]

        return OrderBook(
            symbol=symbol,
            exchange="htx",
            timestamp=tick_data.get("ts", int(time.time() * 1000)),
            bids=bids,
            asks=asks,
        )

    def _parse_ohlcv(self, data: dict) -> OHLCV:
        """Parse HTX kline data into unified OHLCV format."""
        tick_data = data.get("tick", {})
        channel = data.get("ch", "")
        symbol = self._denormalize_symbol(channel.split(".")[1] if "." in channel else "")

        return OHLCV(
            symbol=symbol,
            exchange="htx",
            timestamp=tick_data.get("id", int(time.time() * 1000)),
            open=float(tick_data.get("open", 0)),
            high=float(tick_data.get("high", 0)),
            low=float(tick_data.get("low", 0)),
            close=float(tick_data.get("close", 0)),
            volume=float(tick_data.get("vol", 0)),
            trades=int(tick_data.get("count", 0)),
        )

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1m",
        since: Optional[int] = None,
        limit: int = 500,
    ) -> List[OHLCV]:
        """Fetch historical OHLCV data via REST API."""
        htx_symbol = self._normalize_symbol(symbol)
        params = {
            "symbol": htx_symbol,
            "period": timeframe,
            "size": min(limit, 1000),
        }
        if since:
            params["from"] = since // 1000  # HTX uses seconds

        data = await self._rest_request("GET", "/market/history/kline", params)

        ohlcvs = []
        for candle in data.get("data", []):
            ohlcvs.append(OHLCV(
                symbol=symbol,
                exchange="htx",
                timestamp=candle.get("id", 0) * 1000,
                open=float(candle.get("open", 0)),
                high=float(candle.get("high", 0)),
                low=float(candle.get("low", 0)),
                close=float(candle.get("close", 0)),
                volume=float(candle.get("vol", 0)),
                trades=int(candle.get("count", 0)),
            ))

        return ohlcvs

    async def fetch_orderbook(self, symbol: str, depth: int = 10) -> OrderBook:
        """Fetch current order book snapshot via REST API."""
        htx_symbol = self._normalize_symbol(symbol)
        params = {"symbol": htx_symbol, "type": "step0"}
        data = await self._rest_request("GET", "/market/depth", params)

        tick_data = data.get("tick", {})
        bids = [
            OrderBookLevel(price=float(level[0]), size=float(level[1]))
            for level in tick_data.get("bids", [])
        ]
        asks = [
            OrderBookLevel(price=float(level[0]), size=float(level[1]))
            for level in tick_data.get("asks", [])
        ]

        return OrderBook(
            symbol=symbol,
            exchange="htx",
            timestamp=tick_data.get("ts", int(time.time() * 1000)),
            bids=bids,
            asks=asks,
        )

    async def fetch_ticker(self, symbol: str) -> Tick:
        """Fetch current ticker via REST API."""
        htx_symbol = self._normalize_symbol(symbol)
        params = {"symbol": htx_symbol}
        data = await self._rest_request("GET", "/market/detail/merged", params)

        tick_data = data.get("tick", {})
        return Tick(
            symbol=symbol,
            exchange="htx",
            timestamp=tick_data.get("ts", int(time.time() * 1000)),
            bid=float(tick_data.get("bid", [0])[0]) if isinstance(tick_data.get("bid"), list) else 0,
            ask=float(tick_data.get("ask", [0])[0]) if isinstance(tick_data.get("ask"), list) else 0,
            last_price=float(tick_data.get("close", 0)),
            volume=float(tick_data.get("vol", 0)),
            bid_size=float(tick_data.get("bidSize", 0)),
            ask_size=float(tick_data.get("askSize", 0)),
        )

    async def get_balance(self) -> Dict[str, float]:
        """Get account balance via signed REST API."""
        data = await self._signed_request("GET", "/v1/account/accounts")

        balances = {}
        for account in data.get("data", []):
            asset = account.get("currency", "").upper()
            balance_val = float(account.get("balance", 0))
            if balance_val > 0:
                if asset in balances:
                    balances[asset] += balance_val
                else:
                    balances[asset] = balance_val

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
        htx_symbol = self._normalize_symbol(symbol)
        order_params = {
            "symbol": htx_symbol,
            "type": f"{side.lower()}-{order_type.lower()}",
            "amount": str(quantity),
        }

        if price and order_type.upper() == "LIMIT":
            order_params["price"] = str(price)

        if params:
            order_params.update(params)

        return await self._signed_request("POST", "/v1/order/orders/place", order_params)

    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        """Cancel an order via signed REST API."""
        await self._signed_request("POST", f"/v1/order/orders/{order_id}/submitcancel")
        return True

    async def get_order_status(self, order_id: str, symbol: str) -> Dict[str, Any]:
        """Get order status via signed REST API."""
        data = await self._signed_request("GET", f"/v1/order/orders/{order_id}")
        return data.get("data", {})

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
                raise Exception(f"HTX API error {response.status}: {error_text}")

            return await response.json()

    async def _signed_request(
        self, method: str, path: str, params: Optional[Dict] = None
    ) -> Any:
        """Make a signed REST API request (HTX API v1)."""
        if not self.api_key or not self.api_secret:
            raise ValueError("API key and secret required for signed requests")

        if not self._http_session:
            self._http_session = aiohttp.ClientSession()

        # Rate limiting
        now = time.time()
        if now - self._last_request_time < 0.1:
            await asyncio.sleep(0.1 - (now - self._last_request_time))

        params = params or {}
        params = {k: v for k, v in params.items() if v is not None}

        # HTX signature: HMAC-SHA256 of sorted params
        timestamp = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
        params["AccessKeyId"] = self.api_key
        params["SignatureMethod"] = "HmacSHA256"
        params["SignatureVersion"] = "2"
        params["Timestamp"] = timestamp

        # Sort params alphabetically and build query string
        sorted_params = sorted(params.items(), key=lambda x: x[0])
        query_string = "&".join(f"{k}={v}" for k, v in sorted_params)

        # Build signature payload
        host = self.rest_endpoint.replace("https://", "").replace("http://", "")
        signature_payload = f"{method}\n{host}\n{path}\n{query_string}"

        # Sign with HMAC-SHA256
        signature = hmac.new(
            self.api_secret.encode("utf-8"),
            signature_payload.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

        params["Signature"] = signature

        url = f"{self.rest_endpoint}{path}"

        async with self._http_session.request(
            method, url, params=params
        ) as response:
            self._last_request_time = time.time()

            if response.status != 200:
                error_text = await response.text()
                raise Exception(f"HTX API error {response.status}: {error_text}")

            return await response.json()

    def _normalize_symbol(self, symbol: str) -> str:
        """Convert standard symbol format to HTX format (lowercase, no separator)."""
        return symbol.replace("/", "").lower()

    def _denormalize_symbol(self, symbol: str) -> str:
        """Convert HTX symbol back to standard format."""
        # HTX format: btcusdt -> BTC/USDT
        if symbol.endswith("usdt"):
            return f"{symbol[:-4].upper()}/USDT"
        elif symbol.endswith("usdc"):
            return f"{symbol[:-4].upper()}/USDC"
        return symbol.upper()