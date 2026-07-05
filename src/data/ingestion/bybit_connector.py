"""
Bybit Exchange Connector
========================
Real-time and historical data connector for Bybit exchange.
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


class BybitConnector(BaseConnector):
    """
    Bybit exchange connector implementation.
    
    Supports:
    - Real-time ticker via WebSocket
    - Real-time order book via WebSocket
    - Real-time kline via WebSocket
    - Historical OHLCV via REST API
    - Order placement and management via REST API
    
    Note: Bybit uses linear perpetual and spot markets.
    """

    def __init__(
        self,
        api_key: str = "",
        api_secret: str = "",
        testnet: bool = False,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__("bybit", api_key, api_secret, testnet, config)

        # Endpoints
        if testnet:
            self.ws_endpoint = "wss://stream-testnet.bybit.com/v5/public/spot"
            self.rest_endpoint = "https://api-testnet.bybit.com"
        else:
            self.ws_endpoint = self.config.get(
                "ws_endpoint", "wss://stream.bybit.com/v5/public/spot"
            )
            self.rest_endpoint = self.config.get(
                "rest_endpoint", "https://api.bybit.com"
            )

        # Connection state
        self._ws_connection = None
        self._http_session: Optional[aiohttp.ClientSession] = None
        self._subscribed_streams: set = set()

        # Rate limiting
        self._last_request_time = 0.0

    async def connect(self) -> bool:
        """Establish WebSocket connection to Bybit."""
        try:
            connector = aiohttp.TCPConnector(
                use_dns_cache=True,
                ttl_dns_cache=300,
                resolver=aiohttp.ThreadedResolver(),
            )
            self._http_session = aiohttp.ClientSession(connector=connector)
            self._ws_connection = await websockets.connect(self.ws_endpoint)
            logger.info("Connected to Bybit WebSocket")
            return True
        except Exception as e:
            logger.error(f"Failed to connect to Bybit: {e}")
            return False

    async def disconnect(self) -> bool:
        """Close WebSocket connection."""
        try:
            if self._ws_connection:
                await self._ws_connection.close()
            if self._http_session:
                await self._http_session.close()
            logger.info("Disconnected from Bybit")
            return True
        except Exception as e:
            logger.error(f"Error disconnecting from Bybit: {e}")
            return False

    async def subscribe_ticker(self, symbol: str) -> bool:
        """Subscribe to real-time ticker updates."""
        bybit_symbol = self._normalize_symbol(symbol)
        topic = f"tickers.{bybit_symbol}"
        return await self._subscribe(topic)

    async def subscribe_orderbook(self, symbol: str, depth: int = 10) -> bool:
        """Subscribe to real-time order book updates."""
        bybit_symbol = self._normalize_symbol(symbol)
        topic = f"orderbook.{depth}.{bybit_symbol}"
        return await self._subscribe(topic)

    async def subscribe_ohlcv(self, symbol: str, timeframe: str = "1m") -> bool:
        """Subscribe to real-time kline updates."""
        bybit_symbol = self._normalize_symbol(symbol)
        topic = f"kline.{timeframe}.{bybit_symbol}"
        return await self._subscribe(topic)

    async def _subscribe(self, topic: str) -> bool:
        """Send subscription message to WebSocket."""
        if topic in self._subscribed_streams:
            return True

        subscribe_msg = {
            "op": "subscribe",
            "args": [topic],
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
            "op": "unsubscribe",
            "args": [topic],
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

                topic = data.get("topic", "")

                if topic.startswith("tickers."):
                    tick = self._parse_ticker(data)
                    if self.callbacks.on_tick:
                        await self._safe_callback(self.callbacks.on_tick, tick)

                elif topic.startswith("orderbook."):
                    orderbook = self._parse_orderbook(data)
                    if self.callbacks.on_orderbook:
                        await self._safe_callback(self.callbacks.on_orderbook, orderbook)

                elif topic.startswith("kline."):
                    ohlcv = self._parse_ohlcv(data)
                    if self.callbacks.on_ohlcv:
                        await self._safe_callback(self.callbacks.on_ohlcv, ohlcv)

            except websockets.exceptions.ConnectionClosed:
                logger.warning("Bybit WebSocket connection closed, reconnecting...")
                await self._reconnect()
            except Exception as e:
                logger.error(f"Error in Bybit WebSocket listener: {e}")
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
        """Parse Bybit ticker data into unified Tick format."""
        ticker_data = data.get("data", {})
        symbol = self._denormalize_symbol(ticker_data.get("symbol", ""))

        return Tick(
            symbol=symbol,
            exchange="bybit",
            timestamp=ticker_data.get("timestamp", int(time.time() * 1000)),
            bid=float(ticker_data.get("bid1Price", 0)),
            ask=float(ticker_data.get("ask1Price", 0)),
            last_price=float(ticker_data.get("lastPrice", 0)),
            volume=float(ticker_data.get("volume24h", 0)),
            bid_size=float(ticker_data.get("bid1Size", 0)),
            ask_size=float(ticker_data.get("ask1Size", 0)),
        )

    def _parse_orderbook(self, data: dict) -> OrderBook:
        """Parse Bybit orderbook data into unified OrderBook format."""
        book_data = data.get("data", {})
        symbol = self._denormalize_symbol(book_data.get("s", ""))

        bids = [
            OrderBookLevel(price=float(level[0]), size=float(level[1]))
            for level in book_data.get("b", [])
        ]
        asks = [
            OrderBookLevel(price=float(level[0]), size=float(level[1]))
            for level in book_data.get("a", [])
        ]

        return OrderBook(
            symbol=symbol,
            exchange="bybit",
            timestamp=book_data.get("ts", int(time.time() * 1000)),
            bids=bids,
            asks=asks,
        )

    def _parse_ohlcv(self, data: dict) -> OHLCV:
        """Parse Bybit kline data into unified OHLCV format."""
        kline_data = data.get("data", [])
        if isinstance(kline_data, list) and len(kline_data) > 0:
            candle = kline_data[0]
            symbol = self._denormalize_symbol(candle.get("symbol", ""))
            return OHLCV(
                symbol=symbol,
                exchange="bybit",
                timestamp=candle.get("timestamp", candle.get("start", 0)),
                open=float(candle.get("open", 0)),
                high=float(candle.get("high", 0)),
                low=float(candle.get("low", 0)),
                close=float(candle.get("close", 0)),
                volume=float(candle.get("volume", 0)),
                trades=int(candle.get("turnover", 0)),
            )

        return OHLCV(
            symbol="",
            exchange="bybit",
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
        bybit_symbol = self._normalize_symbol(symbol)
        params = {
            "category": "spot",
            "symbol": bybit_symbol,
            "interval": timeframe,
            "limit": min(limit, 1000),
        }
        if since:
            params["start"] = since

        data = await self._rest_request("GET", "/v5/market/kline", params)

        ohlcvs = []
        for candle in data.get("result", {}).get("list", []):
            if isinstance(candle, list) and len(candle) >= 7:
                ohlcvs.append(OHLCV(
                    symbol=symbol,
                    exchange="bybit",
                    timestamp=int(candle[0]),
                    open=float(candle[1]),
                    high=float(candle[2]),
                    low=float(candle[3]),
                    close=float(candle[4]),
                    volume=float(candle[5]),
                    trades=int(candle[6]),
                ))

        return ohlcvs

    async def fetch_orderbook(self, symbol: str, depth: int = 10) -> OrderBook:
        """Fetch current order book snapshot via REST API."""
        bybit_symbol = self._normalize_symbol(symbol)
        params = {"category": "spot", "symbol": bybit_symbol, "limit": depth}
        data = await self._rest_request("GET", "/v5/market/orderbook", params)

        result = data.get("result", {})
        bids = [
            OrderBookLevel(price=float(level[0]), size=float(level[1]))
            for level in result.get("b", [])
        ]
        asks = [
            OrderBookLevel(price=float(level[0]), size=float(level[1]))
            for level in result.get("a", [])
        ]

        return OrderBook(
            symbol=symbol,
            exchange="bybit",
            timestamp=int(time.time() * 1000),
            bids=bids,
            asks=asks,
        )

    async def fetch_ticker(self, symbol: str) -> Tick:
        """Fetch current ticker via REST API."""
        bybit_symbol = self._normalize_symbol(symbol)
        params = {"category": "spot", "symbol": bybit_symbol}
        data = await self._rest_request("GET", "/v5/market/tickers", params)

        tickers = data.get("result", {}).get("list", [])
        if tickers:
            t = tickers[0]
            return Tick(
                symbol=symbol,
                exchange="bybit",
                timestamp=int(t.get("timestamp", time.time() * 1000)),
                bid=float(t.get("bid1Price", 0)),
                ask=float(t.get("ask1Price", 0)),
                last_price=float(t.get("lastPrice", 0)),
                volume=float(t.get("volume24h", 0)),
                bid_size=float(t.get("bid1Size", 0)),
                ask_size=float(t.get("ask1Size", 0)),
            )

        return Tick(
            symbol=symbol, exchange="bybit",
            timestamp=int(time.time() * 1000),
            bid=0, ask=0, last_price=0, volume=0, bid_size=0, ask_size=0,
        )

    async def get_balance(self) -> Dict[str, float]:
        """Get account balance via signed REST API."""
        data = await self._signed_request("GET", "/v5/account/wallet-balance",
                                          {"accountType": "UNIFIED"})

        balances = {}
        for account in data.get("result", {}).get("list", []):
            for coin in account.get("coin", []):
                wallet_balance = float(coin.get("walletBalance", 0))
                if wallet_balance > 0:
                    balances[coin["coin"]] = wallet_balance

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
        bybit_symbol = self._normalize_symbol(symbol)
        order_params = {
            "category": "spot",
            "symbol": bybit_symbol,
            "side": side.capitalize(),
            "orderType": order_type.capitalize(),
            "qty": str(quantity),
        }

        if price and order_type.upper() == "LIMIT":
            order_params["price"] = str(price)
            order_params["timeInForce"] = "GTC"

        if params:
            order_params.update(params)

        return await self._signed_request("POST", "/v5/order/create", order_params)

    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        """Cancel an order via signed REST API."""
        bybit_symbol = self._normalize_symbol(symbol)
        params = {"category": "spot", "symbol": bybit_symbol, "orderId": order_id}
        await self._signed_request("POST", "/v5/order/cancel", params)
        return True

    async def get_order_status(self, order_id: str, symbol: str) -> Dict[str, Any]:
        """Get order status via signed REST API."""
        bybit_symbol = self._normalize_symbol(symbol)
        params = {"category": "spot", "symbol": bybit_symbol, "orderId": order_id}
        data = await self._signed_request("GET", "/v5/order/history", params)
        orders = data.get("result", {}).get("list", [])
        return orders[0] if orders else {}

    async def _rest_request(
        self, method: str, path: str, params: Optional[Dict] = None
    ) -> Any:
        """Make a REST API request with rate limiting."""
        if not self._http_session:
            self._http_session = aiohttp.ClientSession()

        # Rate limiting
        now = time.time()
        if now - self._last_request_time < 0.02:  # Max 50 requests/second
            await asyncio.sleep(0.02 - (now - self._last_request_time))

        url = f"{self.rest_endpoint}{path}"

        async with self._http_session.request(method, url, params=params) as response:
            self._last_request_time = time.time()

            if response.status != 200:
                error_text = await response.text()
                raise Exception(f"Bybit API error {response.status}: {error_text}")

            return await response.json()

    async def _signed_request(
        self, method: str, path: str, params: Optional[Dict] = None
    ) -> Any:
        """Make a signed REST API request (Bybit API v5)."""
        if not self.api_key or not self.api_secret:
            raise ValueError("API key and secret required for signed requests")

        params = params or {}
        timestamp = str(int(time.time() * 1000))

        # Build signature string
        param_str = ""
        if method == "GET":
            param_str = urlencode(sorted(params.items()))
        else:
            param_str = json.dumps(params)

        sign_str = f"{timestamp}{self.api_key}{param_str}"
        signature = hmac.new(
            self.api_secret.encode("utf-8"),
            sign_str.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

        headers = {
            "X-BAPI-API-KEY": self.api_key,
            "X-BAPI-TIMESTAMP": timestamp,
            "X-BAPI-SIGN": signature,
            "X-BAPI-SIGN-TYPE": "2",
        }

        url = f"{self.rest_endpoint}{path}"

        if not self._http_session:
            self._http_session = aiohttp.ClientSession()

        kwargs = {"headers": headers}
        if method == "GET":
            kwargs["params"] = params
        else:
            kwargs["json"] = params
            headers["Content-Type"] = "application/json"

        async with self._http_session.request(method, url, **kwargs) as response:
            if response.status != 200:
                error_text = await response.text()
                raise Exception(f"Bybit API error {response.status}: {error_text}")

            return await response.json()

    def _normalize_symbol(self, symbol: str) -> str:
        """Normalize symbol to Bybit format (e.g., BTC/USDT -> BTCUSDT)."""
        return symbol.replace("/", "").upper()

    def _denormalize_symbol(self, symbol: str) -> str:
        """Convert Bybit symbol back to standard format."""
        if symbol.endswith("USDT"):
            return f"{symbol[:-4]}/USDT"
        elif symbol.endswith("USDC"):
            return f"{symbol[:-4]}/USDC"
        return symbol
