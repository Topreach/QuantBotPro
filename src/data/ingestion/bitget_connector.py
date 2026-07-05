"""
Bitget Exchange Connector
==========================
Real-time and historical data connector for Bitget exchange.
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


class BitgetConnector(BaseConnector):
    """
    Bitget exchange connector implementation.
    
    Supports:
    - Real-time ticker via WebSocket
    - Real-time order book via WebSocket
    - Real-time kline via WebSocket
    - Historical OHLCV via REST API
    - Order placement and management via REST API
    
    Note: Bitget uses API key + secret + passphrase authentication.
    """

    def __init__(
        self,
        api_key: str = "",
        api_secret: str = "",
        api_passphrase: str = "",
        testnet: bool = False,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__("bitget", api_key, api_secret, testnet, config)
        self.api_passphrase = api_passphrase

        # Endpoints
        if testnet:
            self.ws_endpoint = "wss://ws.bitget.com/v2/ws/public"
            self.rest_endpoint = "https://api.bitget.com"
        else:
            self.ws_endpoint = self.config.get(
                "ws_endpoint", "wss://ws.bitget.com/v2/ws/public"
            )
            self.rest_endpoint = self.config.get(
                "rest_endpoint", "https://api.bitget.com"
            )

        # Connection state
        self._ws_connection = None
        self._http_session: Optional[aiohttp.ClientSession] = None
        self._subscribed_streams: set = set()
        self._ping_task: Optional[asyncio.Task] = None

        # Rate limiting
        self._last_request_time = 0.0

    async def connect(self) -> bool:
        """Establish WebSocket connection to Bitget."""
        try:
            connector = aiohttp.TCPConnector(
                use_dns_cache=True,
                ttl_dns_cache=300,
                resolver=aiohttp.ThreadedResolver(),
            )
            self._http_session = aiohttp.ClientSession(connector=connector)
            self._ws_connection = await websockets.connect(self.ws_endpoint)
            logger.info("Connected to Bitget WebSocket")

            # Start ping task
            self._ping_task = asyncio.create_task(self._ping_loop())

            return True
        except Exception as e:
            logger.error(f"Failed to connect to Bitget: {e}")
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
            logger.info("Disconnected from Bitget")
            return True
        except Exception as e:
            logger.error(f"Error disconnecting from Bitget: {e}")
            return False

    async def _ping_loop(self):
        """Send periodic ping to keep WebSocket alive."""
        while self._running:
            try:
                await asyncio.sleep(20)
                if self._ws_connection:
                    ping_msg = json.dumps({"op": "ping"})
                    await self._ws_connection.send(ping_msg)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Bitget ping error: {e}")

    async def subscribe_ticker(self, symbol: str) -> bool:
        """Subscribe to real-time ticker updates."""
        bitget_symbol = self._normalize_symbol(symbol)
        args = {"instType": "SPOT", "channel": "ticker", "instId": bitget_symbol}
        return await self._subscribe(args)

    async def subscribe_orderbook(self, symbol: str, depth: int = 10) -> bool:
        """Subscribe to real-time order book updates."""
        bitget_symbol = self._normalize_symbol(symbol)
        args = {"instType": "SPOT", "channel": "books", "instId": bitget_symbol}
        return await self._subscribe(args)

    async def subscribe_ohlcv(self, symbol: str, timeframe: str = "1m") -> bool:
        """Subscribe to real-time kline updates."""
        bitget_symbol = self._normalize_symbol(symbol)
        args = {"instType": "SPOT", "channel": f"candle{timeframe}", "instId": bitget_symbol}
        return await self._subscribe(args)

    async def _subscribe(self, args: dict) -> bool:
        """Send subscription message to WebSocket."""
        topic_key = f"{args['channel']}:{args['instId']}"
        if topic_key in self._subscribed_streams:
            return True

        subscribe_msg = {
            "op": "subscribe",
            "args": [args],
        }

        try:
            await self._ws_connection.send(json.dumps(subscribe_msg))
            self._subscribed_streams.add(topic_key)
            logger.debug(f"Subscribed to {topic_key}")
            return True
        except Exception as e:
            logger.error(f"Failed to subscribe to {topic_key}: {e}")
            return False

    async def _unsubscribe(self, args: dict) -> bool:
        """Send unsubscription message to WebSocket."""
        topic_key = f"{args['channel']}:{args['instId']}"
        unsubscribe_msg = {
            "op": "unsubscribe",
            "args": [args],
        }

        try:
            await self._ws_connection.send(json.dumps(unsubscribe_msg))
            self._subscribed_streams.discard(topic_key)
            return True
        except Exception as e:
            logger.error(f"Failed to unsubscribe from {topic_key}: {e}")
            return False

    async def _listen(self):
        """Listen for WebSocket messages and dispatch to callbacks."""
        while self._running:
            try:
                message = await self._ws_connection.recv()
                data = json.loads(message)

                action = data.get("action", "")
                arg = data.get("arg", {})
                channel = arg.get("channel", "")

                if action == "pong":
                    continue
                elif action == "error":
                    logger.error(f"Bitget WS error: {data.get('msg', '')}")
                    continue

                if "ticker" in channel:
                    tick = self._parse_ticker(data)
                    if self.callbacks.on_tick:
                        await self._safe_callback(self.callbacks.on_tick, tick)

                elif "books" in channel:
                    orderbook = self._parse_orderbook(data)
                    if self.callbacks.on_orderbook:
                        await self._safe_callback(self.callbacks.on_orderbook, orderbook)

                elif "candle" in channel:
                    ohlcv = self._parse_ohlcv(data)
                    if self.callbacks.on_ohlcv:
                        await self._safe_callback(self.callbacks.on_ohlcv, ohlcv)

            except websockets.exceptions.ConnectionClosed:
                logger.warning("Bitget WebSocket connection closed, reconnecting...")
                await self._reconnect()
            except Exception as e:
                logger.error(f"Error in Bitget WebSocket listener: {e}")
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
                channel, inst_id = parts
                args = {"instType": "SPOT", "channel": channel, "instId": inst_id}
                await self._subscribe(args)

    def _parse_ticker(self, data: dict) -> Tick:
        """Parse Bitget ticker data into unified Tick format."""
        ticker_data = data.get("data", [{}])[0] if isinstance(data.get("data"), list) else data.get("data", {})
        symbol = self._denormalize_symbol(ticker_data.get("instId", ""))

        return Tick(
            symbol=symbol,
            exchange="bitget",
            timestamp=int(ticker_data.get("ts", time.time() * 1000)),
            bid=float(ticker_data.get("bestBid", 0)),
            ask=float(ticker_data.get("bestAsk", 0)),
            last_price=float(ticker_data.get("lastPr", 0)),
            volume=float(ticker_data.get("baseVol", 0)),
            bid_size=float(ticker_data.get("bidSz", 0)),
            ask_size=float(ticker_data.get("askSz", 0)),
        )

    def _parse_orderbook(self, data: dict) -> OrderBook:
        """Parse Bitget orderbook data into unified OrderBook format."""
        book_data = data.get("data", [{}])[0] if isinstance(data.get("data"), list) else data.get("data", {})
        symbol = self._denormalize_symbol(book_data.get("instId", ""))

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
            exchange="bitget",
            timestamp=int(book_data.get("ts", time.time() * 1000)),
            bids=bids,
            asks=asks,
        )

    def _parse_ohlcv(self, data: dict) -> OHLCV:
        """Parse Bitget kline data into unified OHLCV format."""
        candle_data = data.get("data", [{}])[0] if isinstance(data.get("data"), list) else data.get("data", {})
        symbol = self._denormalize_symbol(candle_data.get("instId", ""))

        return OHLCV(
            symbol=symbol,
            exchange="bitget",
            timestamp=int(candle_data.get("ts", time.time() * 1000)),
            open=float(candle_data.get("open", 0)),
            high=float(candle_data.get("high", 0)),
            low=float(candle_data.get("low", 0)),
            close=float(candle_data.get("close", 0)),
            volume=float(candle_data.get("baseVol", 0)),
            trades=int(candle_data.get("candle", 0)),
        )

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1m",
        since: Optional[int] = None,
        limit: int = 500,
    ) -> List[OHLCV]:
        """Fetch historical OHLCV data via REST API."""
        bitget_symbol = self._normalize_symbol(symbol)
        params = {
            "symbol": bitget_symbol,
            "period": timeframe,
            "limit": min(limit, 1000),
        }
        if since:
            params["after"] = str(since)

        data = await self._rest_request("GET", "/api/v2/spot/market/candles", params)

        ohlcvs = []
        for candle in data.get("data", []):
            if isinstance(candle, list) and len(candle) >= 6:
                ohlcvs.append(OHLCV(
                    symbol=symbol,
                    exchange="bitget",
                    timestamp=int(candle[0]),
                    open=float(candle[1]),
                    high=float(candle[2]),
                    low=float(candle[3]),
                    close=float(candle[4]),
                    volume=float(candle[5]),
                    trades=int(candle[6]) if len(candle) > 6 else 0,
                ))

        return ohlcvs

    async def fetch_orderbook(self, symbol: str, depth: int = 10) -> OrderBook:
        """Fetch current order book snapshot via REST API."""
        bitget_symbol = self._normalize_symbol(symbol)
        params = {"symbol": bitget_symbol, "limit": str(depth)}
        data = await self._rest_request("GET", "/api/v2/spot/market/orderbook", params)

        result = data.get("data", {})
        bids = [
            OrderBookLevel(price=float(level[0]), size=float(level[1]))
            for level in result.get("bids", [])
        ]
        asks = [
            OrderBookLevel(price=float(level[0]), size=float(level[1]))
            for level in result.get("asks", [])
        ]

        return OrderBook(
            symbol=symbol,
            exchange="bitget",
            timestamp=int(time.time() * 1000),
            bids=bids,
            asks=asks,
        )

    async def fetch_ticker(self, symbol: str) -> Tick:
        """Fetch current ticker via REST API."""
        bitget_symbol = self._normalize_symbol(symbol)
        params = {"symbol": bitget_symbol}
        data = await self._rest_request("GET", "/api/v2/spot/market/tickers", params)

        tickers = data.get("data", [])
        if tickers:
            t = tickers[0]
            return Tick(
                symbol=symbol,
                exchange="bitget",
                timestamp=int(t.get("ts", time.time() * 1000)),
                bid=float(t.get("bestBid", 0)),
                ask=float(t.get("bestAsk", 0)),
                last_price=float(t.get("lastPr", 0)),
                volume=float(t.get("baseVol", 0)),
                bid_size=float(t.get("bidSz", 0)),
                ask_size=float(t.get("askSz", 0)),
            )

        return Tick(
            symbol=symbol, exchange="bitget",
            timestamp=int(time.time() * 1000),
            bid=0, ask=0, last_price=0, volume=0, bid_size=0, ask_size=0,
        )

    async def get_balance(self) -> Dict[str, float]:
        """Get account balance via signed REST API."""
        data = await self._signed_request("GET", "/api/v2/spot/account/assets")

        balances = {}
        for asset in data.get("data", []):
            currency = asset["coin"]
            total = float(asset.get("total", 0))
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
        bitget_symbol = self._normalize_symbol(symbol)
        order_params = {
            "symbol": bitget_symbol,
            "side": side.lower(),
            "orderType": order_type.lower(),
            "force": "gtc",
            "size": str(quantity),
        }

        if price and order_type.upper() == "LIMIT":
            order_params["price"] = str(price)

        if params:
            order_params.update(params)

        return await self._signed_request("POST", "/api/v2/spot/trade/place-order", order_params)

    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        """Cancel an order via signed REST API."""
        bitget_symbol = self._normalize_symbol(symbol)
        params = {"symbol": bitget_symbol, "orderId": order_id}
        await self._signed_request("POST", "/api/v2/spot/trade/cancel-order", params)
        return True

    async def get_order_status(self, order_id: str, symbol: str) -> Dict[str, Any]:
        """Get order status via signed REST API."""
        bitget_symbol = self._normalize_symbol(symbol)
        params = {"symbol": bitget_symbol, "orderId": order_id}
        data = await self._signed_request("GET", "/api/v2/spot/trade/orderInfo", params)
        orders = data.get("data", [])
        return orders[0] if orders else {}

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
                raise Exception(f"Bitget API error {response.status}: {error_text}")

            return await response.json()

    async def _signed_request(
        self, method: str, path: str, params: Optional[Dict] = None
    ) -> Any:
        """Make a signed REST API request (Bitget API v2)."""
        if not self.api_key or not self.api_secret:
            raise ValueError("API key and secret required for signed requests")

        timestamp = str(int(time.time() * 1000))

        # Build signature string
        body = ""
        if params:
            body = json.dumps(params)

        sign_str = f"{timestamp}{method.upper()}{path}{body}"
        signature = hmac.new(
            self.api_secret.encode("utf-8"),
            sign_str.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

        # Encrypt passphrase
        passphrase = base64.b64encode(
            hmac.new(
                self.api_passphrase.encode("utf-8"),
                sign_str.encode("utf-8"),
                hashlib.sha256,
            ).digest()
        ).decode("utf-8")

        headers = {
            "ACCESS-KEY": self.api_key,
            "ACCESS-SIGN": signature,
            "ACCESS-TIMESTAMP": timestamp,
            "ACCESS-PASSPHRASE": passphrase,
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
                raise Exception(f"Bitget API error {response.status}: {error_text}")

            return await response.json()

    def _normalize_symbol(self, symbol: str) -> str:
        """Normalize symbol to Bitget format (e.g., BTC/USDT -> BTCUSDT)."""
        return symbol.replace("/", "").upper()

    def _denormalize_symbol(self, symbol: str) -> str:
        """Convert Bitget symbol back to standard format."""
        if symbol.endswith("USDT"):
            return f"{symbol[:-4]}/USDT"
        elif symbol.endswith("USDC"):
            return f"{symbol[:-4]}/USDC"
        return symbol
