"""
Coinbase Exchange Connector
===========================
Real-time and historical data connector for Coinbase exchange.
Uses WebSocket for real-time streams and REST API for historical data.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import time
from typing import Any, Dict, List, Optional, Tuple, Callable
from urllib.parse import urlencode
from datetime import datetime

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


class CoinbaseConnector(BaseConnector):
    """
    Coinbase exchange connector implementation.

    Supports:
    - Real-time ticker via WebSocket feeds
    - Real-time order book via WebSocket feeds (level2)
    - Real-time matches via WebSocket feeds
    - Historical OHLCV via REST API
    - Order placement and management via REST API with CB-ACCESS-SIGN
    """

    def __init__(
        self,
        api_key: str = "",
        api_secret: str = "",
        passphrase: str = "",
        testnet: bool = False,
        config: Optional[Dict[str, Any]] = None,
    ):
        config = config or {}
        super().__init__(
            "coinbase",
            api_key=api_key or config.get("api_key", ""),
            api_secret=api_secret or config.get("api_secret", ""),
            testnet=testnet or config.get("testnet", False),
        )
        self._passphrase = passphrase or config.get("passphrase", "")
        self._ws_url = "wss://advanced-trade-ws.coinbase.com"
        self._rest_url = "https://api.coinbase.com"

        if self._testnet:
            self._ws_url = "wss://advanced-trade-ws.coinbase.com"
            self._rest_url = "https://api-sandbox.coinbase.com"

        self._ws: Optional[websockets.WebSocketClientProtocol] = None
        self._http_session: Optional[aiohttp.ClientSession] = None
        self._running = False
        self._subscriptions: Dict[str, List[str]] = {
            "ticker": [],
            "level2": [],
            "user": [],
        }
        self._callbacks: Dict[str, List[Callable]] = {
            "ticker": [],
            "level2": [],
            "user": [],
        }

        # Rate limiting
        self._last_request_time = 0.0
        self._min_request_interval = 0.3  # ~3 requests per second

    async def connect(self) -> bool:
        """Establish WebSocket connection to Coinbase."""
        try:
            self._http_session = aiohttp.ClientSession()
            self._running = True

            # Connect WebSocket
            self._ws = await websockets.connect(self._ws_url)
            asyncio.create_task(self._listen())

            logger.info("Coinbase connector connected")
            return True
        except Exception as e:
            logger.error(f"Failed to connect to Coinbase: {e}")
            return False

    async def disconnect(self) -> bool:
        """Close WebSocket connection."""
        self._running = False
        try:
            if self._ws:
                await self._ws.close()
                self._ws = None

            if self._http_session:
                await self._http_session.close()
                self._http_session = None

            logger.info("Coinbase connector disconnected")
            return True
        except Exception as e:
            logger.error(f"Error disconnecting Coinbase: {e}")
            return False

    async def subscribe_ticker(self, symbol: str) -> bool:
        """Subscribe to real-time ticker updates."""
        return await self._subscribe("ticker", symbol)

    async def subscribe_orderbook(self, symbol: str, depth: int = 10) -> bool:
        """Subscribe to level2 order book updates."""
        return await self._subscribe("level2", symbol)

    async def subscribe_ohlcv(self, symbol: str, timeframe: str = "1m") -> bool:
        """Subscribe to candlestick updates (Coinbase uses heartbeat/ticker)."""
        return await self._subscribe("ticker", symbol)

    async def _subscribe(self, channel: str, symbol: str) -> bool:
        """Send subscription message to WebSocket."""
        try:
            if not self._ws:
                logger.error("WebSocket not connected")
                return False

            product_id = self._normalize_symbol(symbol)
            subscribe_msg = {
                "type": "subscribe",
                "product_ids": [product_id],
                "channel": channel,
            }

            # Add authentication for private channels
            if channel == "user":
                timestamp = str(int(time.time()))
                message = timestamp + "GET" + "/users/self/verify"
                signature = self._sign(message)
                subscribe_msg["api_key"] = self._api_key
                subscribe_msg["timestamp"] = timestamp
                subscribe_msg["signature"] = signature

            await self._ws.send(json.dumps(subscribe_msg))
            logger.info(f"Subscribed to {channel} for {symbol}")
            return True
        except Exception as e:
            logger.error(f"Failed to subscribe to {channel}: {e}")
            return False

    async def _unsubscribe(self, channel: str, symbol: str) -> bool:
        """Send unsubscription message."""
        try:
            if not self._ws:
                return False

            unsubscribe_msg = {
                "type": "unsubscribe",
                "product_ids": [self._normalize_symbol(symbol)],
                "channel": channel,
            }
            await self._ws.send(json.dumps(unsubscribe_msg))
            return True
        except Exception as e:
            logger.error(f"Failed to unsubscribe: {e}")
            return False

    async def _listen(self):
        """Listen for WebSocket messages."""
        while self._running and self._ws:
            try:
                message = await asyncio.wait_for(self._ws.recv(), timeout=30)
                data = json.loads(message)

                msg_type = data.get("type", "")

                if msg_type == "subscriptions":
                    logger.info(f"Subscriptions confirmed: {data}")
                elif msg_type == "error":
                    logger.error(f"WebSocket error: {data}")
                elif msg_type == "ticker":
                    tick = self._parse_ticker(data)
                    for cb in self._callbacks.get("ticker", []):
                        await self._safe_callback(cb, tick)
                elif msg_type == "snapshot":
                    orderbook = self._parse_orderbook_snapshot(data)
                    for cb in self._callbacks.get("level2", []):
                        await self._safe_callback(cb, orderbook)
                elif msg_type == "l2update":
                    # Incremental update - merge into local orderbook
                    pass
                elif msg_type == "match":
                    # Trade match
                    pass

            except asyncio.TimeoutError:
                try:
                    await self._ws.send(json.dumps({"type": "ping"}))
                except Exception:
                    await self._reconnect()
                    break
            except websockets.exceptions.ConnectionClosed:
                logger.warning("WebSocket connection closed")
                await self._reconnect()
                break
            except Exception as e:
                logger.error(f"WebSocket listen error: {e}")
                break

    async def _reconnect(self):
        """Reconnect WebSocket."""
        logger.info("Reconnecting WebSocket...")
        try:
            if self._ws:
                await self._ws.close()

            self._ws = await websockets.connect(self._ws_url)
            asyncio.create_task(self._listen())

            # Resubscribe
            for channel, symbols in self._subscriptions.items():
                for symbol in symbols:
                    await self._subscribe(channel, symbol)

            logger.info("WebSocket reconnected")
        except Exception as e:
            logger.error(f"Failed to reconnect: {e}")

    async def _safe_callback(self, callback: Callable, data: Any):
        """Safely execute a callback."""
        try:
            if asyncio.iscoroutinefunction(callback):
                await callback(data)
            else:
                callback(data)
        except Exception as e:
            logger.error(f"Callback error: {e}")

    def _parse_ticker(self, data: dict) -> Tick:
        """Parse Coinbase ticker data into unified Tick format."""
        return Tick(
            symbol=data.get("product_id", "").replace("-", ""),
            exchange="coinbase",
            bid=float(data.get("best_bid", 0)),
            ask=float(data.get("best_ask", 0)),
            last=float(data.get("price", 0)),
            volume=float(data.get("volume_24_h", 0)),
            timestamp=int(datetime.fromisoformat(
                data.get("time", datetime.now().isoformat()).replace("Z", "+00:00")
            ).timestamp() * 1000),
        )

    def _parse_orderbook_snapshot(self, data: dict) -> OrderBook:
        """Parse Coinbase order book snapshot."""
        symbol = data.get("product_id", "")
        bids = [
            OrderBookLevel(price=float(level[0]), size=float(level[1]))
            for level in data.get("bids", [])
        ]
        asks = [
            OrderBookLevel(price=float(level[0]), size=float(level[1]))
            for level in data.get("asks", [])
        ]
        return OrderBook(
            symbol=symbol.replace("-", ""),
            exchange="coinbase",
            bids=bids,
            asks=asks,
            timestamp=int(time.time() * 1000),
        )

    def _parse_ohlcv(self, data: list, symbol: str) -> OHLCV:
        """Parse Coinbase candlestick data into unified format."""
        # Coinbase candle format: [time, low, high, open, close, volume]
        return OHLCV(
            symbol=symbol,
            exchange="coinbase",
            timestamp=int(data[0]),
            open=float(data[3]),
            high=float(data[2]),
            low=float(data[1]),
            close=float(data[4]),
            volume=float(data[5]),
        )

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1h",
        limit: int = 100,
        since: Optional[int] = None,
    ) -> List[OHLCV]:
        """Fetch historical OHLCV data via REST API."""
        endpoint = f"/api/v3/brokerage/market/products/{self._normalize_symbol(symbol)}/candles"
        granularity = self._convert_timeframe(timeframe)

        params = {"granularity": str(granularity)}
        if since:
            params["start"] = datetime.fromtimestamp(since / 1000).isoformat()
            params["end"] = datetime.now().isoformat()

        data = await self._rest_request("GET", endpoint, params=params)
        if not data:
            return []

        ohlcv_list = []
        for candle in data.get("candles", []):
            ohlcv_list.append(self._parse_ohlcv(
                [candle["start"], candle["low"], candle["high"],
                 candle["open"], candle["close"], candle["volume"]],
                symbol,
            ))
        return ohlcv_list[:limit]

    async def fetch_orderbook(self, symbol: str, depth: int = 10) -> OrderBook:
        """Fetch current order book snapshot via REST API."""
        endpoint = f"/api/v3/brokerage/market/products/{self._normalize_symbol(symbol)}/book"
        params = {"limit": str(min(depth, 100))}

        data = await self._rest_request("GET", endpoint, params=params)
        if not data:
            return OrderBook(symbol=symbol, exchange="coinbase", bids=[], asks=[], timestamp=0)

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
            exchange="coinbase",
            bids=bids,
            asks=asks,
            timestamp=int(time.time() * 1000),
        )

    async def fetch_ticker(self, symbol: str) -> Tick:
        """Fetch current ticker via REST API."""
        endpoint = f"/api/v3/brokerage/market/products/{self._normalize_symbol(symbol)}"
        data = await self._rest_request("GET", endpoint)
        if not data:
            return Tick(symbol=symbol, exchange="coinbase", bid=0, ask=0, last=0, volume=0, timestamp=0)

        return Tick(
            symbol=symbol,
            exchange="coinbase",
            bid=float(data.get("price", 0)),
            ask=float(data.get("price", 0)),
            last=float(data.get("price", 0)),
            volume=float(data.get("volume_24h", 0)),
            timestamp=int(time.time() * 1000),
        )

    async def get_balance(self) -> Dict[str, float]:
        """Get account balance."""
        endpoint = "/api/v3/brokerage/accounts"
        data = await self._signed_request("GET", endpoint)
        if not data:
            return {}

        balances = {}
        for account in data.get("accounts", []):
            currency = account.get("currency", "")
            available = float(account.get("available_balance", {}).get("value", 0))
            hold = float(account.get("hold", {}).get("value", 0))
            total = available + hold
            if total > 0:
                balances[currency] = total
        return balances

    async def get_positions(self) -> List[Dict[str, Any]]:
        """Get current positions (Coinbase futures)."""
        endpoint = "/api/v3/brokerage/positions"
        data = await self._signed_request("GET", endpoint)
        if not data:
            return []

        positions = []
        for pos in data.get("positions", []):
            size = float(pos.get("net_size", 0))
            if size != 0:
                positions.append({
                    "symbol": pos.get("product_id", ""),
                    "side": "long" if size > 0 else "short",
                    "size": abs(size),
                    "entry_price": float(pos.get("entry_price", 0)),
                    "current_price": float(pos.get("mark_price", 0)),
                    "unrealized_pnl": float(pos.get("unrealized_pnl", 0)),
                    "leverage": float(pos.get("leverage", 1)),
                })
        return positions

    async def place_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        amount: float,
        price: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Place an order on Coinbase."""
        endpoint = "/api/v3/brokerage/orders"

        order_config = {
            "product_id": self._normalize_symbol(symbol),
            "side": side.upper(),
        }

        if order_type.lower() == "market":
            order_config["order_configuration"] = {
                "market_market_ioc": {
                    "quote_size": str(amount * (price or 1)),
                }
            }
        elif order_type.lower() == "limit":
            order_config["order_configuration"] = {
                "limit_limit_gtc": {
                    "base_size": str(amount),
                    "limit_price": str(price or 0),
                }
            }

        data = await self._signed_request("POST", endpoint, data=order_config)
        if not data:
            return {"error": "No response"}

        return {
            "order_id": data.get("order_id", ""),
            "client_order_id": data.get("client_order_id", ""),
            "symbol": symbol,
            "side": side,
            "type": order_type,
            "amount": amount,
            "price": price,
            "status": data.get("status", "unknown"),
            "exchange": "coinbase",
        }

    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        """Cancel an order on Coinbase."""
        endpoint = "/api/v3/brokerage/orders/batch_cancel"
        data = {"order_ids": [order_id]}
        result = await self._signed_request("POST", endpoint, data=data)
        return result is not None

    async def get_order_status(self, order_id: str, symbol: str) -> Dict[str, Any]:
        """Get order status from Coinbase."""
        endpoint = f"/api/v3/brokerage/orders/historical/{order_id}"
        data = await self._signed_request("GET", endpoint)
        if not data:
            return {"status": "unknown"}

        order = data.get("order", {})
        return {
            "order_id": order.get("order_id", ""),
            "symbol": order.get("product_id", ""),
            "side": order.get("side", ""),
            "type": list(order.get("order_configuration", {}).keys())[0] if order.get("order_configuration") else "",
            "amount": float(order.get("filled_size", 0)),
            "filled": float(order.get("filled_size", 0)),
            "price": float(order.get("average_filled_price", 0)),
            "avg_price": float(order.get("average_filled_price", 0)),
            "status": order.get("status", "unknown"),
            "fee": float(order.get("commission", 0)),
            "exchange": "coinbase",
        }

    async def _rest_request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict] = None,
        data: Optional[Dict] = None,
    ) -> Any:
        """Make a REST API request with rate limiting."""
        await self._rate_limit()

        url = f"{self._rest_url}{endpoint}"
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        try:
            async with self._http_session.request(
                method, url, params=params, json=data, headers=headers
            ) as response:
                if response.status == 200:
                    return await response.json()
                else:
                    logger.error(f"Coinbase HTTP {response.status}: {await response.text()}")
                    return None
        except Exception as e:
            logger.error(f"Coinbase request failed: {e}")
            return None

    async def _signed_request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict] = None,
        data: Optional[Dict] = None,
    ) -> Any:
        """Make a signed REST API request."""
        await self._rate_limit()

        timestamp = str(int(time.time()))
        body = json.dumps(data) if data else ""

        # Build request path with query params
        path = endpoint
        if method == "GET" and params:
            path = f"{endpoint}?{urlencode(params)}"

        message = timestamp + method.upper() + path + body
        signature = self._sign(message)

        headers = {
            "CB-ACCESS-KEY": self._api_key,
            "CB-ACCESS-SIGN": signature,
            "CB-ACCESS-TIMESTAMP": timestamp,
            "CB-ACCESS-PASSPHRASE": self._passphrase,
            "Content-Type": "application/json",
        }

        url = f"{self._rest_url}{path}"

        try:
            async with self._http_session.request(
                method, url, headers=headers, data=body if data else None
            ) as response:
                if response.status == 200:
                    return await response.json()
                else:
                    logger.error(f"Coinbase HTTP {response.status}: {await response.text()}")
                    return None
        except Exception as e:
            logger.error(f"Coinbase signed request failed: {e}")
            return None

    def _sign(self, message: str) -> str:
        """Create HMAC SHA256 signature."""
        mac = hmac.new(
            base64.b64decode(self._api_secret),
            message.encode("utf-8"),
            hashlib.sha256,
        )
        return base64.b64encode(mac.digest()).decode("utf-8")

    async def _rate_limit(self):
        """Rate limiting to avoid API throttling."""
        now = time.time()
        elapsed = now - self._last_request_time
        if elapsed < self._min_request_interval:
            await asyncio.sleep(self._min_request_interval - elapsed)
        self._last_request_time = time.time()

    def _normalize_symbol(self, symbol: str) -> str:
        """Normalize symbol to Coinbase format (e.g., BTCUSDT -> BTC-USDT)."""
        if "-" not in symbol:
            for quote in ["USDT", "USDC", "BUSD", "BTC", "ETH", "EUR", "GBP"]:
                if symbol.endswith(quote) and len(symbol) > len(quote):
                    return f"{symbol[:-len(quote)]}-{quote}"
        return symbol

    def _convert_timeframe(self, timeframe: str) -> int:
        """Convert unified timeframe to Coinbase granularity in seconds."""
        mapping = {
            "1m": 60,
            "5m": 300,
            "15m": 900,
            "30m": 1800,
            "1h": 3600,
            "2h": 7200,
            "6h": 21600,
            "1d": 86400,
        }
        return mapping.get(timeframe, 3600)
