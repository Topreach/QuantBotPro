"""
Kraken Exchange Connector
=========================
Real-time and historical data connector for Kraken exchange.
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

# Kraken uses different names for some currencies
KRAKEN_SYMBOL_MAP = {
    "BTC": "XBT",
    "DOGE": "XDG",
}

# Reverse mapping for denormalization
REVERSE_SYMBOL_MAP = {v: k for k, v in KRAKEN_SYMBOL_MAP.items()}


class KrakenConnector(BaseConnector):
    """
    Kraken exchange connector implementation.
    
    Supports:
    - Real-time ticker via WebSocket
    - Real-time order book via WebSocket
    - Real-time OHLCV via WebSocket
    - Historical OHLCV via REST API
    - Order placement and management via REST API
    
    Note: Kraken uses XBT instead of BTC, XDG instead of DOGE.
    """

    def __init__(
        self,
        api_key: str = "",
        api_secret: str = "",
        testnet: bool = False,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__("kraken", api_key, api_secret, testnet, config)

        # Endpoints
        self.ws_endpoint = self.config.get(
            "ws_endpoint", "wss://ws.kraken.com"
        )
        self.rest_endpoint = self.config.get(
            "rest_endpoint", "https://api.kraken.com"
        )

        # Connection state
        self._ws_connection = None
        self._http_session: Optional[aiohttp.ClientSession] = None
        self._subscribed_streams: set = set()
        self._subscription_ids: Dict[str, int] = {}
        self._req_id_counter = 0

        # Rate limiting
        self._last_request_time = 0.0
        self._request_count = 0
        self._rate_limit_reset = 0.0

    async def connect(self) -> bool:
        """Establish WebSocket connection to Kraken."""
        try:
            connector = aiohttp.TCPConnector(
                use_dns_cache=True,
                ttl_dns_cache=300,
                resolver=aiohttp.ThreadedResolver(),
            )
            self._http_session = aiohttp.ClientSession(connector=connector)
            self._ws_connection = await websockets.connect(self.ws_endpoint)
            logger.info("Connected to Kraken WebSocket")
            return True
        except Exception as e:
            logger.error(f"Failed to connect to Kraken: {e}")
            return False

    async def disconnect(self) -> bool:
        """Close WebSocket connection."""
        try:
            if self._ws_connection:
                await self._ws_connection.close()
            if self._http_session:
                await self._http_session.close()
            logger.info("Disconnected from Kraken")
            return True
        except Exception as e:
            logger.error(f"Error disconnecting from Kraken: {e}")
            return False

    async def subscribe_ticker(self, symbol: str) -> bool:
        """Subscribe to real-time ticker updates."""
        kraken_pair = self._normalize_symbol(symbol)
        channel_name = f"ticker:{kraken_pair}"
        if channel_name in self._subscribed_streams:
            return True

        self._req_id_counter += 1
        subscribe_msg = {
            "event": "subscribe",
            "pair": [kraken_pair],
            "subscription": {"name": "ticker"},
            "reqid": self._req_id_counter,
        }

        try:
            await self._ws_connection.send(json.dumps(subscribe_msg))
            self._subscribed_streams.add(channel_name)
            self._subscription_ids[channel_name] = self._req_id_counter
            logger.debug(f"Subscribed to Kraken ticker for {symbol}")
            return True
        except Exception as e:
            logger.error(f"Failed to subscribe to Kraken ticker for {symbol}: {e}")
            return False

    async def subscribe_orderbook(self, symbol: str, depth: int = 10) -> bool:
        """Subscribe to real-time order book updates."""
        kraken_pair = self._normalize_symbol(symbol)
        channel_name = f"book:{kraken_pair}"
        if channel_name in self._subscribed_streams:
            return True

        self._req_id_counter += 1
        subscribe_msg = {
            "event": "subscribe",
            "pair": [kraken_pair],
            "subscription": {"name": "book", "depth": depth},
            "reqid": self._req_id_counter,
        }

        try:
            await self._ws_connection.send(json.dumps(subscribe_msg))
            self._subscribed_streams.add(channel_name)
            self._subscription_ids[channel_name] = self._req_id_counter
            logger.debug(f"Subscribed to Kraken orderbook for {symbol}")
            return True
        except Exception as e:
            logger.error(f"Failed to subscribe to Kraken orderbook for {symbol}: {e}")
            return False

    async def subscribe_ohlcv(self, symbol: str, timeframe: str = "1m") -> bool:
        """Subscribe to real-time OHLCV updates."""
        kraken_pair = self._normalize_symbol(symbol)
        channel_name = f"ohlcv:{kraken_pair}"
        if channel_name in self._subscribed_streams:
            return True

        self._req_id_counter += 1
        subscribe_msg = {
            "event": "subscribe",
            "pair": [kraken_pair],
            "subscription": {"name": "ohlc", "interval": self._kraken_interval(timeframe)},
            "reqid": self._req_id_counter,
        }

        try:
            await self._ws_connection.send(json.dumps(subscribe_msg))
            self._subscribed_streams.add(channel_name)
            self._subscription_ids[channel_name] = self._req_id_counter
            logger.debug(f"Subscribed to Kraken OHLCV for {symbol}")
            return True
        except Exception as e:
            logger.error(f"Failed to subscribe to Kraken OHLCV for {symbol}: {e}")
            return False

    def _kraken_interval(self, timeframe: str) -> int:
        """Convert standard timeframe to Kraken interval."""
        mapping = {
            "1m": 1, "5m": 5, "15m": 15, "30m": 30,
            "1h": 60, "4h": 240, "1d": 1440, "1w": 10080,
        }
        return mapping.get(timeframe, 1)

    async def _listen(self):
        """Listen for WebSocket messages and dispatch to callbacks."""
        while self._running:
            try:
                message = await self._ws_connection.recv()
                data = json.loads(message)

                # Kraken sends array messages for data, dict for events
                if isinstance(data, list):
                    if len(data) >= 4:
                        channel = data[2]  # channel name
                        pair = data[3] if len(data) > 3 else ""

                        if channel == "ticker":
                            tick = self._parse_ticker(data)
                            if self.callbacks.on_tick:
                                await self._safe_callback(self.callbacks.on_tick, tick)

                        elif channel == "book":
                            orderbook = self._parse_orderbook(data)
                            if self.callbacks.on_orderbook:
                                await self._safe_callback(self.callbacks.on_orderbook, orderbook)

                        elif channel == "ohlc":
                            ohlcv = self._parse_ohlcv(data)
                            if self.callbacks.on_ohlcv:
                                await self._safe_callback(self.callbacks.on_ohlcv, ohlcv)

                elif isinstance(data, dict):
                    event = data.get("event", "")
                    if event == "heartbeat":
                        continue
                    elif event == "subscriptionStatus":
                        status = data.get("status", "")
                        if status == "error":
                            logger.error(f"Kraken subscription error: {data.get('errorMessage', '')}")

            except websockets.exceptions.ConnectionClosed:
                logger.warning("Kraken WebSocket connection closed, reconnecting...")
                await self._reconnect()
            except Exception as e:
                logger.error(f"Error in Kraken WebSocket listener: {e}")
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
        for stream in list(self._subscribed_streams):
            # Parse channel and pair from stream name
            parts = stream.split(":", 1)
            if len(parts) == 2:
                channel, pair = parts
                symbol = self._denormalize_symbol(pair)
                if channel == "ticker":
                    await self.subscribe_ticker(symbol)
                elif channel == "book":
                    await self.subscribe_orderbook(symbol)
                elif channel == "ohlcv":
                    await self.subscribe_ohlcv(symbol)

    def _parse_ticker(self, data: list) -> Tick:
        """Parse Kraken ticker data into unified Tick format."""
        ticker_data = data[1]
        pair = data[3]
        symbol = self._denormalize_symbol(pair)

        # Kraken ticker: a=ask, b=bid, c=last, v=volume
        ask = float(ticker_data.get("a", [0])[0]) if isinstance(ticker_data.get("a"), list) else 0
        bid = float(ticker_data.get("b", [0])[0]) if isinstance(ticker_data.get("b"), list) else 0
        last = float(ticker_data.get("c", [0])[0]) if isinstance(ticker_data.get("c"), list) else 0
        volume = float(ticker_data.get("v", [0])[0]) if isinstance(ticker_data.get("v"), list) else 0

        return Tick(
            symbol=symbol,
            exchange="kraken",
            timestamp=int(time.time() * 1000),
            bid=bid,
            ask=ask,
            last_price=last,
            volume=volume,
            bid_size=0,
            ask_size=0,
        )

    def _parse_orderbook(self, data: list) -> OrderBook:
        """Parse Kraken orderbook data into unified OrderBook format."""
        book_data = data[1]
        pair = data[3]
        symbol = self._denormalize_symbol(pair)
        timestamp = int(time.time() * 1000)

        bids = []
        asks = []

        # Kraken book: {"bs": [[price, vol, ts], ...], "as": [[price, vol, ts], ...]}
        if isinstance(book_data, dict):
            for bid in book_data.get("bs", []):
                if isinstance(bid, list) and len(bid) >= 2:
                    bids.append(OrderBookLevel(price=float(bid[0]), size=float(bid[1])))
            for ask in book_data.get("as", []):
                if isinstance(ask, list) and len(ask) >= 2:
                    asks.append(OrderBookLevel(price=float(ask[0]), size=float(ask[1])))

        return OrderBook(
            symbol=symbol,
            exchange="kraken",
            timestamp=timestamp,
            bids=bids,
            asks=asks,
        )

    def _parse_ohlcv(self, data: list) -> OHLCV:
        """Parse Kraken OHLCV data into unified OHLCV format."""
        ohlcv_data = data[1]
        pair = data[3]
        symbol = self._denormalize_symbol(pair)

        # Kraken OHLC: [time, open, high, low, close, vwap, volume, count]
        if isinstance(ohlcv_data, list) and len(ohlcv_data) >= 8:
            return OHLCV(
                symbol=symbol,
                exchange="kraken",
                timestamp=int(ohlcv_data[0]) * 1000,  # Kraken uses seconds
                open=float(ohlcv_data[1]),
                high=float(ohlcv_data[2]),
                low=float(ohlcv_data[3]),
                close=float(ohlcv_data[4]),
                volume=float(ohlcv_data[6]),
                trades=int(ohlcv_data[7]),
            )

        return OHLCV(
            symbol=symbol,
            exchange="kraken",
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
        kraken_pair = self._normalize_symbol(symbol)
        params = {
            "pair": kraken_pair,
            "interval": self._kraken_interval(timeframe),
        }
        if since:
            params["since"] = since // 1000  # Kraken uses seconds

        data = await self._rest_request("GET", "/0/public/OHLC", params)

        ohlcvs = []
        pair_data = data.get("result", {}).get(kraken_pair, [])
        for kline in pair_data[:limit]:
            if isinstance(kline, list) and len(kline) >= 8:
                ohlcvs.append(OHLCV(
                    symbol=symbol,
                    exchange="kraken",
                    timestamp=int(kline[0]) * 1000,
                    open=float(kline[1]),
                    high=float(kline[2]),
                    low=float(kline[3]),
                    close=float(kline[4]),
                    volume=float(kline[6]),
                    trades=int(kline[7]),
                ))

        return ohlcvs

    async def fetch_orderbook(self, symbol: str, depth: int = 10) -> OrderBook:
        """Fetch current order book snapshot via REST API."""
        kraken_pair = self._normalize_symbol(symbol)
        params = {"pair": kraken_pair, "count": depth}
        data = await self._rest_request("GET", "/0/public/Depth", params)

        pair_data = data.get("result", {}).get(kraken_pair, {})
        bids = [
            OrderBookLevel(price=float(level[0]), size=float(level[1]))
            for level in pair_data.get("bids", [])
        ]
        asks = [
            OrderBookLevel(price=float(level[0]), size=float(level[1]))
            for level in pair_data.get("asks", [])
        ]

        return OrderBook(
            symbol=symbol,
            exchange="kraken",
            timestamp=int(time.time() * 1000),
            bids=bids,
            asks=asks,
        )

    async def fetch_ticker(self, symbol: str) -> Tick:
        """Fetch current ticker via REST API."""
        kraken_pair = self._normalize_symbol(symbol)
        params = {"pair": kraken_pair}
        data = await self._rest_request("GET", "/0/public/Ticker", params)

        pair_data = data.get("result", {}).get(kraken_pair, {})
        ask = float(pair_data.get("a", [0])[0]) if isinstance(pair_data.get("a"), list) else 0
        bid = float(pair_data.get("b", [0])[0]) if isinstance(pair_data.get("b"), list) else 0
        last = float(pair_data.get("c", [0])[0]) if isinstance(pair_data.get("c"), list) else 0
        volume = float(pair_data.get("v", [0])[0]) if isinstance(pair_data.get("v"), list) else 0

        return Tick(
            symbol=symbol,
            exchange="kraken",
            timestamp=int(time.time() * 1000),
            bid=bid,
            ask=ask,
            last_price=last,
            volume=volume,
            bid_size=0,
            ask_size=0,
        )

    async def get_balance(self) -> Dict[str, float]:
        """Get account balance via signed REST API."""
        data = await self._signed_request("POST", "/0/private/Balance")

        balances = {}
        for asset, balance in data.get("result", {}).items():
            amount = float(balance)
            if amount > 0:
                # Convert Kraken asset names back (XBT -> BTC)
                std_asset = REVERSE_SYMBOL_MAP.get(asset, asset)
                balances[std_asset] = amount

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
        kraken_pair = self._normalize_symbol(symbol)
        order_params = {
            "pair": kraken_pair,
            "type": side.lower(),
            "ordertype": order_type.lower(),
            "volume": quantity,
        }

        if price and order_type.upper() == "LIMIT":
            order_params["price"] = price

        if params:
            order_params.update(params)

        return await self._signed_request("POST", "/0/private/AddOrder", order_params)

    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        """Cancel an order via signed REST API."""
        params = {"txid": order_id}
        await self._signed_request("POST", "/0/private/CancelOrder", params)
        return True

    async def get_order_status(self, order_id: str, symbol: str) -> Dict[str, Any]:
        """Get order status via signed REST API."""
        params = {"txid": order_id}
        data = await self._signed_request("POST", "/0/private/QueryOrders", params)
        return data.get("result", {}).get(order_id, {})

    async def _rest_request(
        self, method: str, path: str, params: Optional[Dict] = None
    ) -> Any:
        """Make a REST API request with rate limiting."""
        if not self._http_session:
            self._http_session = aiohttp.ClientSession()

        # Rate limiting: max 10 req/s for public endpoints
        now = time.time()
        if now - self._last_request_time < 0.1:
            await asyncio.sleep(0.1 - (now - self._last_request_time))

        url = f"{self.rest_endpoint}{path}"

        async with self._http_session.request(method, url, params=params) as response:
            self._last_request_time = time.time()

            if response.status != 200:
                error_text = await response.text()
                raise Exception(f"Kraken API error {response.status}: {error_text}")

            return await response.json()

    async def _signed_request(
        self, method: str, path: str, params: Optional[Dict] = None
    ) -> Any:
        """Make a signed REST API request (Kraken API v0)."""
        if not self.api_key or not self.api_secret:
            raise ValueError("API key and secret required for signed requests")

        params = params or {}
        params["nonce"] = int(time.time() * 1000)

        # Kraken signature: HMAC-SHA512 of (path + SHA256(nonce + urlencoded_params))
        urlencoded = urlencode(params)
        message = urlencoded.encode("utf-8")
        sha256_hash = hashlib.sha256(
            str(params["nonce"]).encode("utf-8") + message
        ).digest()

        # Decode base64 secret
        decoded_secret = base64.b64decode(self.api_secret)
        signature = hmac.new(
            decoded_secret,
            path.encode("utf-8") + sha256_hash,
            hashlib.sha512,
        ).digest()

        headers = {
            "API-Key": self.api_key,
            "API-Sign": base64.b64encode(signature).decode("utf-8"),
        }

        url = f"{self.rest_endpoint}{path}"

        if not self._http_session:
            self._http_session = aiohttp.ClientSession()

        async with self._http_session.request(
            method, url, data=params, headers=headers
        ) as response:
            if response.status != 200:
                error_text = await response.text()
                raise Exception(f"Kraken API error {response.status}: {error_text}")

            return await response.json()

    def _normalize_symbol(self, symbol: str) -> str:
        """Normalize symbol to Kraken format (e.g., BTC/USDT -> XBT/USDT)."""
        parts = symbol.replace("/", "").upper().split("USDT")
        base = parts[0]
        # Map common names to Kraken names
        base = KRAKEN_SYMBOL_MAP.get(base, base)
        quote = "USD" if len(parts) > 1 and parts[1] == "" else "USDT"
        return f"{base}/{quote}"

    def _denormalize_symbol(self, symbol: str) -> str:
        """Convert Kraken symbol back to standard format."""
        # Kraken format: XBT/USDT or XBT/USD
        parts = symbol.split("/")
        if len(parts) == 2:
            base = parts[0]
            quote = parts[1]
            # Map Kraken names back
            base = REVERSE_SYMBOL_MAP.get(base, base)
            if quote == "USD":
                return f"{base}/USDT"
            return f"{base}/{quote}"
        return symbol
