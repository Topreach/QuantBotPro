"""
Binance Exchange Connector
==========================
Real-time and historical data connector for Binance exchange.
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


class BinanceConnector(BaseConnector):
    """
    Binance exchange connector implementation.
    
    Supports:
    - Real-time ticker via WebSocket streams
    - Real-time order book via WebSocket streams
    - Real-time kline/candle via WebSocket streams
    - Historical OHLCV via REST API
    - Order placement and management via REST API
    """
    
    def __init__(
        self,
        api_key: str = "",
        api_secret: str = "",
        testnet: bool = False,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__("binance", api_key, api_secret, testnet, config)
        
        # Endpoints
        if testnet:
            self.ws_endpoint = "wss://testnet.binance.vision/ws"
            self.rest_endpoint = "https://testnet.binance.vision"
        else:
            self.ws_endpoint = self.config.get(
                "ws_endpoint", "wss://stream.binance.com:9443/ws"
            )
            self.rest_endpoint = self.config.get(
                "rest_endpoint", "https://api.binance.com"
            )
        
        # Connection state
        self._ws_connection = None
        self._http_session: Optional[aiohttp.ClientSession] = None
        self._subscribed_streams: set = set()
        self._listen_key: Optional[str] = None
        
        # Rate limiting
        self._request_weight = 0
        self._last_request_time = 0.0
    
    async def connect(self) -> bool:
        """Establish connection to Binance REST API and WebSocket."""
        try:
            # Use TCPConnector with threaded DNS resolver to avoid aiodns issues on Windows
            connector = aiohttp.TCPConnector(
                use_dns_cache=True,
                ttl_dns_cache=300,
                resolver=aiohttp.ThreadedResolver(),
            )
            # Always create HTTP session first — needed for REST API calls (fetch_ohlcv, etc.)
            if self._http_session is None or self._http_session.closed:
                self._http_session = aiohttp.ClientSession(connector=connector)
            
            # Try WebSocket connection (optional — REST API works without it)
            try:
                self._ws_connection = await websockets.connect(self.ws_endpoint)
                logger.info("Connected to Binance WebSocket")
            except Exception as ws_err:
                logger.warning(f"WebSocket connection failed (REST API still available): {ws_err}")
            
            self._connected = True
            logger.info(f"Connected to {self.exchange_name} (REST API: {self.rest_endpoint})")
            return True
        except Exception as e:
            logger.error(f"Failed to connect to {self.exchange_name}: {e}")
            self._connected = False
            return False
    
    async def disconnect(self) -> bool:
        """Close WebSocket connection."""
        try:
            if self._ws_connection:
                await self._ws_connection.close()
            if self._http_session:
                await self._http_session.close()
            logger.info("Disconnected from Binance")
            return True
        except Exception as e:
            logger.error(f"Error disconnecting from Binance: {e}")
            return False
    
    async def subscribe_ticker(self, symbol: str) -> bool:
        """Subscribe to real-time ticker updates."""
        stream_name = f"{symbol.lower()}@ticker"
        return await self._subscribe(stream_name)
    
    async def subscribe_orderbook(self, symbol: str, depth: int = 10) -> bool:
        """Subscribe to real-time order book updates."""
        stream_name = f"{symbol.lower()}@depth{depth}@100ms"
        return await self._subscribe(stream_name)
    
    async def subscribe_ohlcv(self, symbol: str, timeframe: str = "1m") -> bool:
        """Subscribe to real-time kline/candle updates."""
        stream_name = f"{symbol.lower()}@kline_{timeframe}"
        return await self._subscribe(stream_name)
    
    async def _subscribe(self, stream_name: str) -> bool:
        """Send subscription message to WebSocket."""
        if stream_name in self._subscribed_streams:
            return True
        
        subscribe_msg = {
            "method": "SUBSCRIBE",
            "params": [stream_name],
            "id": int(time.time() * 1000),
        }
        
        try:
            await self._ws_connection.send(json.dumps(subscribe_msg))
            self._subscribed_streams.add(stream_name)
            logger.debug(f"Subscribed to {stream_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to subscribe to {stream_name}: {e}")
            return False
    
    async def _unsubscribe(self, stream_name: str) -> bool:
        """Send unsubscription message to WebSocket."""
        unsubscribe_msg = {
            "method": "UNSUBSCRIBE",
            "params": [stream_name],
            "id": int(time.time() * 1000),
        }
        
        try:
            await self._ws_connection.send(json.dumps(unsubscribe_msg))
            self._subscribed_streams.discard(stream_name)
            return True
        except Exception as e:
            logger.error(f"Failed to unsubscribe from {stream_name}: {e}")
            return False
    
    async def _listen(self):
        """Listen for WebSocket messages and dispatch to callbacks."""
        while self._running:
            try:
                message = await self._ws_connection.recv()
                data = json.loads(message)
                
                # Handle different event types
                if "e" in data:
                    event_type = data["e"]
                    
                    if event_type == "24hrTicker":
                        tick = self._parse_ticker(data)
                        if self.callbacks.on_tick:
                            await self._safe_callback(self.callbacks.on_tick, tick)
                    
                    elif event_type == "depthUpdate":
                        orderbook = self._parse_orderbook(data)
                        if self.callbacks.on_orderbook:
                            await self._safe_callback(self.callbacks.on_orderbook, orderbook)
                    
                    elif event_type == "kline":
                        ohlcv = self._parse_ohlcv(data)
                        if self.callbacks.on_ohlcv:
                            await self._safe_callback(self.callbacks.on_ohlcv, ohlcv)
            
            except websockets.exceptions.ConnectionClosed:
                logger.warning("Binance WebSocket connection closed, reconnecting...")
                await self._reconnect()
            except Exception as e:
                logger.error(f"Error in Binance WebSocket listener: {e}")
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
            await self._subscribe(stream)
    
    def _parse_ticker(self, data: dict) -> Tick:
        """Parse Binance ticker data into unified Tick format."""
        return Tick(
            symbol=data["s"],
            exchange="binance",
            timestamp=data["E"],
            bid=float(data.get("b", 0)),
            ask=float(data.get("a", 0)),
            last_price=float(data.get("c", 0)),
            volume=float(data.get("v", 0)),
            bid_size=float(data.get("B", 0)),
            ask_size=float(data.get("A", 0)),
        )
    
    def _parse_orderbook(self, data: dict) -> OrderBook:
        """Parse Binance depth update into unified OrderBook format."""
        bids = [
            OrderBookLevel(price=float(level[0]), size=float(level[1]))
            for level in data.get("b", [])
        ]
        asks = [
            OrderBookLevel(price=float(level[0]), size=float(level[1]))
            for level in data.get("a", [])
        ]
        
        return OrderBook(
            symbol=data["s"],
            exchange="binance",
            timestamp=data["E"],
            bids=bids,
            asks=asks,
        )
    
    def _parse_ohlcv(self, data: dict) -> OHLCV:
        """Parse Binance kline data into unified OHLCV format."""
        kline = data["k"]
        return OHLCV(
            symbol=data["s"],
            exchange="binance",
            timestamp=kline["t"],
            open=float(kline["o"]),
            high=float(kline["h"]),
            low=float(kline["l"]),
            close=float(kline["c"]),
            volume=float(kline["v"]),
            trades=int(kline.get("n", 0)),
        )
    
    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1m",
        since: Optional[int] = None,
        limit: int = 500,
    ) -> List[OHLCV]:
        """Fetch historical OHLCV data via REST API."""
        binance_symbol = self._normalize_symbol(symbol)
        params = {
            "symbol": binance_symbol,
            "interval": timeframe,
            "limit": min(limit, 1000),
        }
        if since:
            params["startTime"] = since
        
        data = await self._rest_request("GET", "/api/v3/klines", params)
        
        ohlcvs = []
        for kline in data:
            ohlcvs.append(OHLCV(
                symbol=symbol,
                exchange="binance",
                timestamp=kline[0],
                open=float(kline[1]),
                high=float(kline[2]),
                low=float(kline[3]),
                close=float(kline[4]),
                volume=float(kline[5]),
                trades=int(kline[8]),
            ))
        
        return ohlcvs
    
    async def fetch_orderbook(self, symbol: str, depth: int = 10) -> OrderBook:
        """Fetch current order book snapshot via REST API."""
        params = {"symbol": self._normalize_symbol(symbol), "limit": depth}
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
            exchange="binance",
            timestamp=int(time.time() * 1000),
            bids=bids,
            asks=asks,
        )
    
    async def fetch_ticker(self, symbol: str) -> Tick:
        """Fetch current ticker via REST API."""
        params = {"symbol": self._normalize_symbol(symbol)}
        data = await self._rest_request("GET", "/api/v3/ticker/24hr", params)
        
        return Tick(
            symbol=data["symbol"],
            exchange="binance",
            timestamp=data["closeTime"],
            bid=float(data.get("bidPrice", 0)),
            ask=float(data.get("askPrice", 0)),
            last_price=float(data["lastPrice"]),
            volume=float(data["volume"]),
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
            if free > 0 or locked > 0:
                balances[balance["asset"]] = free + locked
        
        return balances
    
    async def get_positions(self) -> List[Dict[str, Any]]:
        """Get current positions (futures)."""
        # For spot, positions are just balances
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
        order_params = {
            "symbol": symbol.upper(),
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
        params = {"symbol": symbol.upper(), "orderId": order_id}
        await self._signed_request("DELETE", "/api/v3/order", params)
        return True
    
    async def get_order_status(self, order_id: str, symbol: str) -> Dict[str, Any]:
        """Get order status via signed REST API."""
        params = {"symbol": symbol.upper(), "orderId": order_id}
        return await self._signed_request("GET", "/api/v3/order", params)
    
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
                raise Exception(f"Binance API error {response.status}: {error_text}")
            
            return await response.json()
    
    async def _signed_request(
        self, method: str, path: str, params: Optional[Dict] = None
    ) -> Any:
        """Make a signed REST API request."""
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
        
        headers = {"X-MBX-APIKEY": self.api_key}
        url = f"{self.rest_endpoint}{path}"
        
        if not self._http_session:
            self._http_session = aiohttp.ClientSession()
        
        async with self._http_session.request(
            method, url, params=params, headers=headers
        ) as response:
            if response.status != 200:
                error_text = await response.text()
                raise Exception(f"Binance API error {response.status}: {error_text}")
            
            return await response.json()
    
    def _normalize_symbol(self, symbol: str) -> str:
        """Normalize symbol to Binance format (e.g., BTC/USDT -> BTCUSDT)."""
        return symbol.replace("/", "").upper()
    
    def _denormalize_symbol(self, symbol: str) -> str:
        """Convert Binance symbol back to standard format."""
        # Simple heuristic: assume last 4 chars are quote currency
        if symbol.endswith("USDT"):
            return f"{symbol[:-4]}/USDT"
        elif symbol.endswith("BUSD"):
            return f"{symbol[:-4]}/BUSD"
        return symbol
