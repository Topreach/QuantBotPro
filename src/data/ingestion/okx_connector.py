"""
OKX Exchange Connector
======================
Real-time and historical data connector for OKX exchange.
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


class OKXConnector(BaseConnector):
    """
    OKX exchange connector implementation.

    Supports:
    - Real-time ticker via WebSocket streams
    - Real-time order book via WebSocket streams
    - Real-time candlestick via WebSocket streams
    - Historical OHLCV via REST API
    - Order placement and management via REST API with signing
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
            "okx",
            api_key=api_key or config.get("api_key", ""),
            api_secret=api_secret or config.get("api_secret", ""),
            testnet=testnet or config.get("testnet", False),
        )
        self._passphrase = passphrase or config.get("passphrase", "")
        self._ws_url = "wss://ws.okx.com:8443/ws/v5/public"
        self._private_ws_url = "wss://ws.okx.com:8443/ws/v5/private"
        self._rest_url = "https://www.okx.com"

        if self._testnet:
            self._ws_url = "wss://wspap.okx.com:8443/ws/v5/public"
            self._private_ws_url = "wss://wspap.okx.com:8443/ws/v5/private"
            self._rest_url = "https://www.okx.com"

        self._ws_connections: Dict[str, Any] = {}
        self._http_session: Optional[aiohttp.ClientSession] = None
        self._running = False
        self._subscriptions: Dict[str, List[str]] = {
            "ticker": [],
            "orderbook": [],
            "ohlcv": [],
        }
        self._callbacks: Dict[str, List[Callable]] = {
            "ticker": [],
            "orderbook": [],
            "ohlcv": [],
        }

        # Rate limiting
        self._rate_limiter = asyncio.Queue(maxsize=20)
        self._last_request_time = 0.0
        self._min_request_interval = 0.1  # 100ms between requests

    async def connect(self) -> bool:
        """Establish WebSocket connection to OKX."""
        try:
            self._http_session = aiohttp.ClientSession()
            self._running = True

            # Start rate limiter
            asyncio.create_task(self._rate_limit_worker())

            logger.info("OKX connector connected")
            return True
        except Exception as e:
            logger.error(f"Failed to connect to OKX: {e}")
            return False

    async def disconnect(self) -> bool:
        """Close WebSocket connection."""
        self._running = False
        try:
            for ws in self._ws_connections.values():
                await ws.close()
            self._ws_connections.clear()

            if self._http_session:
                await self._http_session.close()
                self._http_session = None

            logger.info("OKX connector disconnected")
            return True
        except Exception as e:
            logger.error(f"Error disconnecting OKX: {e}")
            return False

    async def subscribe_ticker(self, symbol: str) -> bool:
        """Subscribe to real-time ticker updates."""
        return await self._subscribe("tickers", f"tickers.{symbol}")

    async def subscribe_orderbook(self, symbol: str, depth: int = 5) -> bool:
        """Subscribe to order book updates."""
        channel = f"books{depth if depth <= 5 else ''}"
        return await self._subscribe(channel, f"{channel}.{symbol}")

    async def subscribe_ohlcv(self, symbol: str, timeframe: str = "1m") -> bool:
        """Subscribe to candlestick updates."""
        return await self._subscribe("candle", f"candle{timeframe}.{symbol}")

    async def _subscribe(self, channel: str, inst_id: str) -> bool:
        """Send subscription message to WebSocket."""
        try:
            ws_url = self._ws_url
            if channel not in self._ws_connections:
                ws = await websockets.connect(ws_url)
                self._ws_connections[channel] = ws
                asyncio.create_task(self._listen(channel))

            ws = self._ws_connections[channel]
            subscribe_msg = {
                "op": "subscribe",
                "args": [{"channel": channel, "instId": inst_id.split(".")[-1]}],
            }
            await ws.send(json.dumps(subscribe_msg))
            logger.info(f"Subscribed to {channel} for {inst_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to subscribe to {channel}: {e}")
            return False

    async def _unsubscribe(self, channel: str, inst_id: str) -> bool:
        """Send unsubscription message."""
        try:
            ws = self._ws_connections.get(channel)
            if ws:
                unsubscribe_msg = {
                    "op": "unsubscribe",
                    "args": [{"channel": channel, "instId": inst_id}],
                }
                await ws.send(json.dumps(unsubscribe_msg))
                return True
            return False
        except Exception as e:
            logger.error(f"Failed to unsubscribe: {e}")
            return False

    async def _listen(self, channel: str):
        """Listen for WebSocket messages."""
        ws = self._ws_connections.get(channel)
        if not ws:
            return

        while self._running:
            try:
                message = await asyncio.wait_for(ws.recv(), timeout=30)
                data = json.loads(message)

                if "event" in data:
                    if data["event"] == "subscribe":
                        logger.info(f"Subscription confirmed: {data}")
                    elif data["event"] == "error":
                        logger.error(f"WebSocket error: {data}")
                    continue

                if "arg" in data and "data" in data:
                    await self._process_message(channel, data)

            except asyncio.TimeoutError:
                # Send ping to keep connection alive
                try:
                    ping_msg = {"op": "ping"}
                    await ws.send(json.dumps(ping_msg))
                except Exception:
                    await self._reconnect(channel)
                    break
            except websockets.exceptions.ConnectionClosed:
                logger.warning(f"WebSocket connection closed for {channel}")
                await self._reconnect(channel)
                break
            except Exception as e:
                logger.error(f"WebSocket listen error: {e}")
                break

    async def _process_message(self, channel: str, data: dict):
        """Process incoming WebSocket message."""
        arg = data.get("arg", {})
        channel_name = arg.get("channel", "")
        inst_id = arg.get("instId", "")
        records = data.get("data", [])

        for record in records:
            try:
                if "ticker" in channel_name:
                    tick = self._parse_ticker(record, inst_id)
                    for cb in self._callbacks.get("ticker", []):
                        await self._safe_callback(cb, tick)
                elif "books" in channel_name:
                    orderbook = self._parse_orderbook(record, inst_id)
                    for cb in self._callbacks.get("orderbook", []):
                        await self._safe_callback(cb, orderbook)
                elif "candle" in channel_name:
                    ohlcv = self._parse_ohlcv(record, inst_id)
                    for cb in self._callbacks.get("ohlcv", []):
                        await self._safe_callback(cb, ohlcv)
            except Exception as e:
                logger.error(f"Error processing message: {e}")

    async def _reconnect(self, channel: str):
        """Reconnect WebSocket for a channel."""
        logger.info(f"Reconnecting {channel} WebSocket...")
        try:
            old_ws = self._ws_connections.get(channel)
            if old_ws:
                await old_ws.close()

            ws = await websockets.connect(self._ws_url)
            self._ws_connections[channel] = ws
            asyncio.create_task(self._listen(channel))

            # Resubscribe
            for inst_id in self._subscriptions.get(channel, []):
                await self._subscribe(channel, inst_id)

            logger.info(f"Reconnected {channel} WebSocket")
        except Exception as e:
            logger.error(f"Failed to reconnect {channel}: {e}")

    async def _safe_callback(self, callback: Callable, data: Any):
        """Safely execute a callback."""
        try:
            if asyncio.iscoroutinefunction(callback):
                await callback(data)
            else:
                callback(data)
        except Exception as e:
            logger.error(f"Callback error: {e}")

    def _parse_ticker(self, data: dict, symbol: str) -> Tick:
        """Parse OKX ticker data into unified Tick format."""
        return Tick(
            symbol=symbol.replace("-", ""),
            exchange="okx",
            bid=float(data.get("bidPx", 0)),
            ask=float(data.get("askPx", 0)),
            last=float(data.get("last", 0)),
            volume=float(data.get("vol24h", 0)),
            timestamp=int(datetime.fromisoformat(
                data.get("ts", datetime.now().isoformat()).replace("Z", "+00:00")
            ).timestamp() * 1000),
        )

    def _parse_orderbook(self, data: dict, symbol: str) -> OrderBook:
        """Parse OKX order book data into unified format."""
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
            exchange="okx",
            bids=bids,
            asks=asks,
            timestamp=int(datetime.fromisoformat(
                data.get("ts", datetime.now().isoformat()).replace("Z", "+00:00")
            ).timestamp() * 1000),
        )

    def _parse_ohlcv(self, data: dict, symbol: str) -> OHLCV:
        """Parse OKX candlestick data into unified format."""
        # OKX candle format: [ts, o, h, l, c, vol, volCcy, volCcyQuote, confirm]
        return OHLCV(
            symbol=symbol.replace("-", ""),
            exchange="okx",
            timestamp=int(data[0]),
            open=float(data[1]),
            high=float(data[2]),
            low=float(data[3]),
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
        endpoint = "/api/v5/market/candles"
        params = {
            "instId": self._normalize_symbol(symbol),
            "bar": self._convert_timeframe(timeframe),
            "limit": min(limit, 300),
        }
        if since:
            params["before"] = str(since)

        data = await self._rest_request("GET", endpoint, params=params)
        if not data:
            return []

        ohlcv_list = []
        for candle in data:
            ohlcv_list.append(OHLCV(
                symbol=symbol,
                exchange="okx",
                timestamp=int(candle[0]),
                open=float(candle[1]),
                high=float(candle[2]),
                low=float(candle[3]),
                close=float(candle[4]),
                volume=float(candle[5]),
            ))
        return ohlcv_list

    async def fetch_orderbook(self, symbol: str, depth: int = 10) -> OrderBook:
        """Fetch current order book snapshot via REST API."""
        endpoint = "/api/v5/market/books"
        params = {
            "instId": self._normalize_symbol(symbol),
            "sz": str(depth),
        }

        data = await self._rest_request("GET", endpoint, params=params)
        if not data or not isinstance(data, list) or len(data) == 0:
            return OrderBook(symbol=symbol, exchange="okx", bids=[], asks=[], timestamp=0)

        book = data[0]
        bids = [
            OrderBookLevel(price=float(level[0]), size=float(level[1]))
            for level in book.get("bids", [])
        ]
        asks = [
            OrderBookLevel(price=float(level[0]), size=float(level[1]))
            for level in book.get("asks", [])
        ]
        return OrderBook(
            symbol=symbol,
            exchange="okx",
            bids=bids,
            asks=asks,
            timestamp=int(book.get("ts", 0)),
        )

    async def fetch_ticker(self, symbol: str) -> Tick:
        """Fetch current ticker via REST API."""
        endpoint = "/api/v5/market/ticker"
        params = {"instId": self._normalize_symbol(symbol)}

        data = await self._rest_request("GET", endpoint, params=params)
        if not data:
            return Tick(symbol=symbol, exchange="okx", bid=0, ask=0, last=0, volume=0, timestamp=0)

        return Tick(
            symbol=symbol,
            exchange="okx",
            bid=float(data.get("bidPx", 0)),
            ask=float(data.get("askPx", 0)),
            last=float(data.get("last", 0)),
            volume=float(data.get("vol24h", 0)),
            timestamp=int(data.get("ts", 0)),
        )

    async def get_balance(self) -> Dict[str, float]:
        """Get account balance."""
        endpoint = "/api/v5/account/balance"
        data = await self._signed_request("GET", endpoint)
        if not data:
            return {}

        balances = {}
        for detail in data[0].get("details", []):
            currency = detail.get("ccy", "")
            equity = float(detail.get("eq", 0))
            if equity > 0:
                balances[currency] = equity
        return balances

    async def get_positions(self) -> List[Dict[str, Any]]:
        """Get current positions."""
        endpoint = "/api/v5/account/positions"
        data = await self._signed_request("GET", endpoint)
        if not data:
            return []

        positions = []
        for pos in data:
            if float(pos.get("pos", 0)) != 0:
                positions.append({
                    "symbol": pos.get("instId", ""),
                    "side": "long" if float(pos.get("pos", 0)) > 0 else "short",
                    "size": abs(float(pos.get("pos", 0))),
                    "entry_price": float(pos.get("avgPx", 0)),
                    "current_price": float(pos.get("markPx", 0)),
                    "unrealized_pnl": float(pos.get("upl", 0)),
                    "leverage": float(pos.get("lever", 1)),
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
        """Place an order on OKX."""
        endpoint = "/api/v5/trade/order"
        params = {
            "instId": self._normalize_symbol(symbol),
            "tdMode": "cross",
            "side": side.lower(),
            "ordType": order_type.lower(),
            "sz": str(amount),
        }
        if price and order_type.lower() in ("limit", "post_only"):
            params["px"] = str(price)

        data = await self._signed_request("POST", endpoint, data=params)
        if not data or not isinstance(data, list):
            return {"error": "No response"}

        order = data[0]
        return {
            "order_id": order.get("ordId", ""),
            "client_order_id": order.get("clOrdId", ""),
            "symbol": symbol,
            "side": side,
            "type": order_type,
            "amount": amount,
            "price": price,
            "status": order.get("state", "unknown"),
            "exchange": "okx",
        }

    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        """Cancel an order on OKX."""
        endpoint = "/api/v5/trade/cancel-order"
        params = {
            "instId": self._normalize_symbol(symbol),
            "ordId": order_id,
        }
        data = await self._signed_request("POST", endpoint, data=params)
        return data is not None

    async def get_order_status(self, order_id: str, symbol: str) -> Dict[str, Any]:
        """Get order status from OKX."""
        endpoint = "/api/v5/trade/order"
        params = {
            "instId": self._normalize_symbol(symbol),
            "ordId": order_id,
        }
        data = await self._signed_request("GET", endpoint, params=params)
        if not data or not isinstance(data, list):
            return {"status": "unknown"}

        order = data[0]
        return {
            "order_id": order.get("ordId", ""),
            "symbol": symbol,
            "side": order.get("side", ""),
            "type": order.get("ordType", ""),
            "amount": float(order.get("sz", 0)),
            "filled": float(order.get("accFillSz", 0)),
            "price": float(order.get("px", 0)),
            "avg_price": float(order.get("avgPx", 0)),
            "status": order.get("state", "unknown"),
            "fee": float(order.get("fee", 0)),
            "exchange": "okx",
        }

    async def _rest_request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict] = None,
        data: Optional[Dict] = None,
    ) -> Any:
        """Make a REST API request with rate limiting."""
        await self._rate_limiter.put(1)

        url = f"{self._rest_url}{endpoint}"
        headers = {"Content-Type": "application/json"}

        try:
            async with self._http_session.request(
                method, url, params=params, json=data, headers=headers
            ) as response:
                if response.status == 200:
                    result = await response.json()
                    if result.get("code") == "0":
                        return result.get("data", [])
                    else:
                        logger.error(f"OKX API error: {result.get('msg', 'unknown')}")
                        return None
                else:
                    logger.error(f"OKX HTTP {response.status}: {await response.text()}")
                    return None
        except Exception as e:
            logger.error(f"OKX request failed: {e}")
            return None

    async def _signed_request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict] = None,
        data: Optional[Dict] = None,
    ) -> Any:
        """Make a signed REST API request."""
        await self._rate_limiter.put(1)

        timestamp = datetime.utcnow().isoformat(timespec="milliseconds") + "Z"
        body = ""

        if method == "GET" and params:
            query_string = urlencode(params)
            url = f"{self._rest_url}{endpoint}?{query_string}"
            sign_string = f"{timestamp}{method}{endpoint}?{query_string}"
        else:
            url = f"{self._rest_url}{endpoint}"
            if data:
                body = json.dumps(data)
            sign_string = f"{timestamp}{method}{endpoint}{body}"

        # Create signature
        mac = hmac.new(
            self._api_secret.encode("utf-8"),
            sign_string.encode("utf-8"),
            hashlib.sha256,
        )
        signature = base64.b64encode(mac.digest()).decode("utf-8")

        headers = {
            "OK-ACCESS-KEY": self._api_key,
            "OK-ACCESS-SIGN": signature,
            "OK-ACCESS-TIMESTAMP": timestamp,
            "OK-ACCESS-PASSPHRASE": self._passphrase,
            "Content-Type": "application/json",
        }

        try:
            async with self._http_session.request(
                method, url, headers=headers, data=body if data else None
            ) as response:
                if response.status == 200:
                    result = await response.json()
                    if result.get("code") == "0":
                        return result.get("data", [])
                    else:
                        logger.error(f"OKX API error: {result.get('msg', 'unknown')}")
                        return None
                else:
                    logger.error(f"OKX HTTP {response.status}: {await response.text()}")
                    return None
        except Exception as e:
            logger.error(f"OKX signed request failed: {e}")
            return None

    async def _rate_limit_worker(self):
        """Rate limiter to ensure we don't exceed API limits."""
        while self._running:
            try:
                await asyncio.sleep(self._min_request_interval)
                if not self._rate_limiter.empty():
                    self._rate_limiter.get_nowait()
            except asyncio.QueueEmpty:
                pass
            except Exception:
                pass

    def _normalize_symbol(self, symbol: str) -> str:
        """Normalize symbol to OKX format (e.g., BTCUSDT -> BTC-USDT)."""
        if "-" not in symbol:
            # Insert dash before USDT, USDC, BUSD, etc.
            for quote in ["USDT", "USDC", "BUSD", "BTC", "ETH"]:
                if symbol.endswith(quote) and len(symbol) > len(quote):
                    return f"{symbol[:-len(quote)]}-{quote}"
        return symbol

    def _convert_timeframe(self, timeframe: str) -> str:
        """Convert unified timeframe to OKX format."""
        mapping = {
            "1m": "1m",
            "5m": "5m",
            "15m": "15m",
            "30m": "30m",
            "1h": "1H",
            "2h": "2H",
            "4h": "4H",
            "6h": "6H",
            "12h": "12H",
            "1d": "1D",
            "1w": "1W",
            "1M": "1M",
        }
        return mapping.get(timeframe, "1H")
