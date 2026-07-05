"""
KuCoin Exchange Connector
==========================
Real-time and historical data connector for KuCoin exchange.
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


class KuCoinConnector(BaseConnector):
    """
    KuCoin exchange connector implementation.
    
    Supports:
    - Real-time ticker via WebSocket
    - Real-time order book via WebSocket
    - Real-time kline via WebSocket
    - Historical OHLCV via REST API
    - Order placement and management via REST API
    
    Note: KuCoin requires a WebSocket token obtained via REST before connecting.
    """

    def __init__(
        self,
        api_key: str = "",
        api_secret: str = "",
        api_passphrase: str = "",
        testnet: bool = False,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__("kucoin", api_key, api_secret, testnet, config)
        self.api_passphrase = api_passphrase

        # Endpoints
        self.ws_endpoint = self.config.get(
            "ws_endpoint", "wss://push.kucoin.com"
        )
        self.rest_endpoint = self.config.get(
            "rest_endpoint", "https://api.kucoin.com"
        )

        # Connection state
        self._ws_connection = None
        self._http_session: Optional[aiohttp.ClientSession] = None
        self._subscribed_streams: set = set()
        self._ws_token: Optional[str] = None
        self._ws_instance: Optional[str] = None
        self._ping_task: Optional[asyncio.Task] = None

        # Rate limiting
        self._last_request_time = 0.0

    async def _get_ws_token(self) -> Tuple[str, str]:
        """Get WebSocket token from KuCoin REST API."""
        data = await self._rest_request("POST", "/api/v1/bullet-public")
        token_data = data.get("data", {})
        return token_data.get("token", ""), token_data.get("instanceServers", [{}])[0].get("endpoint", "")

    async def connect(self) -> bool:
        """Establish WebSocket connection to KuCoin."""
        try:
            connector = aiohttp.TCPConnector(
                use_dns_cache=True,
                ttl_dns_cache=300,
                resolver=aiohttp.ThreadedResolver(),
            )
            self._http_session = aiohttp.ClientSession(connector=connector)

            # Get WebSocket token
            token, endpoint = await self._get_ws_token()
            self._ws_token = token
            self._ws_instance = endpoint or self.ws_endpoint

            ws_url = f"{self._ws_instance}?token={token}"
            self._ws_connection = await websockets.connect(ws_url)
            logger.info("Connected to KuCoin WebSocket")

            # Start ping task
            self._ping_task = asyncio.create_task(self._ping_loop())

            return True
        except Exception as e:
            logger.error(f"Failed to connect to KuCoin: {e}")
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
            logger.info("Disconnected from KuCoin")
            return True
        except Exception as e:
            logger.error(f"Error disconnecting from KuCoin: {e}")
            return False

    async def _ping_loop(self):
        """Send periodic ping to keep WebSocket alive."""
        while self._running:
            try:
                await asyncio.sleep(20)
                if self._ws_connection:
                    ping_msg = json.dumps({"id": str(int(time.time() * 1000)), "type": "ping"})
                    await self._ws_connection.send(ping_msg)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"KuCoin ping error: {e}")

    async def subscribe_ticker(self, symbol: str) -> bool:
        """Subscribe to real-time ticker updates."""
        kucoin_symbol = self._normalize_symbol(symbol)
        topic = f"/market/ticker:{kucoin_symbol}"
        return await self._subscribe(topic)

    async def subscribe_orderbook(self, symbol: str, depth: int = 10) -> bool:
        """Subscribe to real-time order book updates."""
        kucoin_symbol = self._normalize_symbol(symbol)
        topic = f"/market/level2:{kucoin_symbol}"
        return await self._subscribe(topic)

    async def subscribe_ohlcv(self, symbol: str, timeframe: str = "1m") -> bool:
        """Subscribe to real-time kline updates."""
        kucoin_symbol = self._normalize_symbol(symbol)
        topic = f"/market/candles:{kucoin_symbol}_{timeframe}"
        return await self._subscribe(topic)

    async def _subscribe(self, topic: str) -> bool:
        """Send subscription message to WebSocket."""
        if topic in self._subscribed_streams:
            return True

        subscribe_msg = {
            "id": str(int(time.time() * 1000)),
            "type": "subscribe",
            "topic": topic,
            "privateChannel": False,
            "response": True,
        }

        try:
            await self._ws_connection.send(json.dumps(subscribe_msg))
            self._subscribed_streams.add(topic)
            logger.debug(f"Subscribed to {topic}")
            return True
        except Exception as e:
            logger.error(f"Failed to subscribe to {topic}: {e}")
            return False

    async def _unsubscribe(self, topic: str) -> bool:
        """Send unsubscription message to WebSocket."""
        unsubscribe_msg = {
            "id": str(int(time.time() * 1000)),
            "type": "unsubscribe",
            "topic": topic,
        }

        try:
            await self._ws_connection.send(json.dumps(unsubscribe_msg))
            self._subscribed_streams.discard(topic)
            return True
        except Exception as e:
            logger.error(f"Failed to unsubscribe from {topic}: {e}")
            return False

    async def _listen(self):
        """Listen for WebSocket messages and dispatch to callbacks."""
        while self._running:
            try:
                message = await self._ws_connection.recv()
                data = json.loads(message)

                msg_type = data.get("type", "")
                topic = data.get("topic", "")
                subject = data.get("subject", "")

                if msg_type == "pong":
                    continue
                elif msg_type == "ack":
                    continue
                elif msg_type == "message" or subject:
                    if "ticker" in topic:
                        tick = self._parse_ticker(data)
                        if self.callbacks.on_tick:
                            await self._safe_callback(self.callbacks.on_tick, tick)

                    elif "level2" in topic:
                        orderbook = self._parse_orderbook(data)
                        if self.callbacks.on_orderbook:
                            await self._safe_callback(self.callbacks.on_orderbook, orderbook)

                    elif "candles" in topic:
                        ohlcv = self._parse_ohlcv(data)
                        if self.callbacks.on_ohlcv:
                            await self._safe_callback(self.callbacks.on_ohlcv, ohlcv)

            except websockets.exceptions.ConnectionClosed:
                logger.warning("KuCoin WebSocket connection closed, reconnecting...")
                await self._reconnect()
            except Exception as e:
                logger.error(f"Error in KuCoin WebSocket listener: {e}")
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
        for topic in list(self._subscribed_streams):
            await self._subscribe(topic)

    def _parse_ticker(self, data: dict) -> Tick:
        """Parse KuCoin ticker data into unified Tick format."""
        ticker_data = data.get("data", {})
        symbol = self._denormalize_symbol(ticker_data.get("symbol", ""))

        return Tick(
            symbol=symbol,
            exchange="kucoin",
            timestamp=ticker_data.get("time", int(time.time() * 1000)),
            bid=float(ticker_data.get("bestBid", 0)),
            ask=float(ticker_data.get("bestAsk", 0)),
            last_price=float(ticker_data.get("price", 0)),
            volume=float(ticker_data.get("size", 0)),
            bid_size=float(ticker_data.get("bestBidSize", 0)),
            ask_size=float(ticker_data.get("bestAskSize", 0)),
        )

    def _parse_orderbook(self, data: dict) -> OrderBook:
        """Parse KuCoin orderbook data into unified OrderBook format."""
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
            exchange="kucoin",
            timestamp=book_data.get("timestamp", book_data.get("time", int(time.time() * 1000))),
            bids=bids,
            asks=asks,
        )

    def _parse_ohlcv(self, data: dict) -> OHLCV:
        """Parse KuCoin kline data into unified OHLCV format."""
        candle_data = data.get("data", {})
        symbol = self._denormalize_symbol(candle_data.get("symbol", ""))

        # KuCoin candles: [time, open, close, high, low, volume, turnover]
        candles = candle_data.get("candles", [])
        if isinstance(candles, list) and len(candles) >= 6:
            return OHLCV(
                symbol=symbol,
                exchange="kucoin",
                timestamp=int(candles[0]),
                open=float(candles[1]),
                high=float(candles[2]),
                low=float(candles[3]),
                close=float(candles[4]),
                volume=float(candles[5]),
                trades=int(candles[6]) if len(candles) > 6 else 0,
            )

        return OHLCV(
            symbol=symbol,
            exchange="kucoin",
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
        kucoin_symbol = self._normalize_symbol(symbol)
        params = {
            "symbol": kucoin_symbol,
            "type": timeframe,
            "limit": min(limit, 1000),
        }
        if since:
            params["startAt"] = since // 1000  # KuCoin uses seconds

        data = await self._rest_request("GET", "/api/v1/market/candles", params)

        ohlcvs = []
        for candle in data.get("data", []):
            if isinstance(candle, list) and len(candle) >= 6:
                ohlcvs.append(OHLCV(
                    symbol=symbol,
                    exchange="kucoin",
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
        kucoin_symbol = self._normalize_symbol(symbol)
        params = {"symbol": kucoin_symbol}
        data = await self._rest_request("GET", "/api/v1/market/orderbook/level2_20", params)

        book_data = data.get("data", {})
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
            exchange="kucoin",
            timestamp=int(time.time() * 1000),
            bids=bids,
            asks=asks,
        )

    async def fetch_ticker(self, symbol: str) -> Tick:
        """Fetch current ticker via REST API."""
        kucoin_symbol = self._normalize_symbol(symbol)
        params = {"symbol": kucoin_symbol}
        data = await self._rest_request("GET", "/api/v1/market/orderbook/level1", params)

        ticker_data = data.get("data", {})
        return Tick(
            symbol=symbol,
            exchange="kucoin",
            timestamp=ticker_data.get("time", int(time.time() * 1000)),
            bid=float(ticker_data.get("bestBid", 0)),
            ask=float(ticker_data.get("bestAsk", 0)),
            last_price=float(ticker_data.get("price", 0)),
            volume=float(ticker_data.get("size", 0)),
            bid_size=float(ticker_data.get("bestBidSize", 0)),
            ask_size=float(ticker_data.get("bestAskSize", 0)),
        )

    async def get_balance(self) -> Dict[str, float]:
        """Get account balance via signed REST API."""
        data = await self._signed_request("GET", "/api/v1/accounts")

        balances = {}
        for account in data.get("data", []):
            asset = account["currency"]
            available = float(account.get("available", 0))
            holds = float(account.get("holds", 0))
            total = available + holds
            if total > 0:
                balances[asset] = total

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
        kucoin_symbol = self._normalize_symbol(symbol)
        order_params = {
            "symbol": kucoin_symbol,
            "side": side.lower(),
            "type": order_type.lower(),
            "size": str(quantity),
        }

        if price and order_type.upper() == "LIMIT":
            order_params["price"] = str(price)

        if params:
            order_params.update(params)

        return await self._signed_request("POST", "/api/v1/orders", order_params)

    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        """Cancel an order via signed REST API."""
        await self._signed_request("DELETE", f"/api/v1/orders/{order_id}")
        return True

    async def get_order_status(self, order_id: str, symbol: str) -> Dict[str, Any]:
        """Get order status via signed REST API."""
        data = await self._signed_request("GET", f"/api/v1/orders/{order_id}")
        return data.get("data", {})

    async def _rest_request(
        self, method: str, path: str, params: Optional[Dict] = None
    ) -> Any:
        """Make a REST API request with rate limiting."""
        if not self._http_session:
            self._http_session = aiohttp.ClientSession()

        # Rate limiting
        now = time.time()
        if now - self._last_request_time < 0.033:  # Max 30 requests/second
            await asyncio.sleep(0.033 - (now - self._last_request_time))

        url = f"{self.rest_endpoint}{path}"

        async with self._http_session.request(method, url, params=params) as response:
            self._last_request_time = time.time()

            if response.status != 200:
                error_text = await response.text()
                raise Exception(f"KuCoin API error {response.status}: {error_text}")

            return await response.json()

    async def _signed_request(
        self, method: str, path: str, params: Optional[Dict] = None
    ) -> Any:
        """Make a signed REST API request (KuCoin API v1)."""
        if not self.api_key or not self.api_secret:
            raise ValueError("API key and secret required for signed requests")

        now = int(time.time() * 1000)
        str_to_sign = str(now) + method.upper() + path

        if params and method == "GET":
            query_string = urlencode(params)
            str_to_sign += query_string
        elif params and method in ("POST", "PUT", "DELETE"):
            body = json.dumps(params)
            str_to_sign += body

        signature = base64.b64encode(
            hmac.new(
                self.api_secret.encode("utf-8"),
                str_to_sign.encode("utf-8"),
                hashlib.sha256,
            ).digest()
        ).decode("utf-8")

        # Encrypt passphrase
        passphrase = base64.b64encode(
            hmac.new(
                self.api_secret.encode("utf-8"),
                self.api_passphrase.encode("utf-8"),
                hashlib.sha256,
            ).digest()
        ).decode("utf-8")

        headers = {
            "KC-API-KEY": self.api_key,
            "KC-API-SIGN": signature,
            "KC-API-TIMESTAMP": str(now),
            "KC-API-PASSPHRASE": passphrase,
            "KC-API-KEY-VERSION": "2",
        }

        url = f"{self.rest_endpoint}{path}"

        if not self._http_session:
            self._http_session = aiohttp.ClientSession()

        kwargs = {"headers": headers}
        if method == "GET":
            kwargs["params"] = params
        elif method in ("POST", "PUT"):
            kwargs["json"] = params
            headers["Content-Type"] = "application/json"
        elif method == "DELETE":
            kwargs["params"] = params

        async with self._http_session.request(method, url, **kwargs) as response:
            if response.status != 200:
                error_text = await response.text()
                raise Exception(f"KuCoin API error {response.status}: {error_text}")

            return await response.json()

    def _normalize_symbol(self, symbol: str) -> str:
        """Normalize symbol to KuCoin format (e.g., BTC/USDT -> BTC-USDT)."""
        return symbol.replace("/", "-").upper()

    def _denormalize_symbol(self, symbol: str) -> str:
        """Convert KuCoin symbol back to standard format."""
        if "-" in symbol:
            parts = symbol.split("-")
            return f"{parts[0]}/{parts[1]}"
        return symbol
