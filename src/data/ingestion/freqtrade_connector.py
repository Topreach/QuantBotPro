"""
Freqtrade Connector
===================
Bridges to a running Freqtrade instance via its REST API.

Freqtrade is an open-source crypto trading bot framework. When running
with `--api-server`, it exposes a REST API on port 8080 by default.

This connector allows the trading system to:
  - Fetch OHLCV data from Freqtrade's internal data store
  - Retrieve open trades, profit/loss, and performance metrics
  - Leverage Freqtrade's exchange abstraction as an alternative data source
  - Use Freqtrade's backtesting data for analysis

Freqtrade does NOT support:
  - Direct WebSocket streaming (it has its own internal websocket)
  - Order placement via this connector (use ExchangeClient for execution)
  - Real-time order book subscriptions

NOTE: Freqtrade must be running with `--api-server` enabled for this
connector to function. Default API URL: http://localhost:8080
"""

import asyncio
import logging
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
import pandas as pd

from .base_connector import BaseConnector, OHLCV, OrderBook, Tick

logger = logging.getLogger(__name__)


class FreqtradeConnector(BaseConnector):
    """
    Bridge connector to a running Freqtrade instance.

    Provides market data and trading status via Freqtrade's REST API.
    Does NOT support WebSocket streaming, direct order placement, or
    real-time order book subscriptions — those are handled by other
    components (ExchangeClient, exchange-specific connectors).

    Freqtrade must be started with `--api-server` flag and the API
    credentials must match what is configured here.
    """

    def __init__(self, api_key: str = "", config: Optional[Dict[str, Any]] = None):
        super().__init__("freqtrade", api_key, "", False, config)
        self.api_url = self.config.get(
            "api_url",
            "http://localhost:8080"
        )
        self.api_username = self.config.get("api_username", "freqtrade")
        self.api_password = self.config.get("api_password", "")
        self._http_session: Optional[aiohttp.ClientSession] = None
        self._jwt_token: Optional[str] = None
        self._token_expiry: float = 0.0

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._http_session is None or self._http_session.closed:
            self._http_session = aiohttp.ClientSession(
                headers={"Accept": "application/json"}
            )
        return self._http_session

    async def _authenticate(self) -> bool:
        """Authenticate with Freqtrade API and obtain JWT token."""
        session = await self._get_session()
        url = f"{self.api_url}/api/v1/token"
        payload = {
            "username": self.api_username,
            "password": self.api_password,
        }
        try:
            async with session.post(
                url, json=payload, timeout=aiohttp.ClientTimeout(total=10)
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    self._jwt_token = data.get("access_token", "")
                    # Default expiry: 30 minutes from now
                    self._token_expiry = time.time() + 1500
                    return True
                return False
        except Exception as e:
            logger.warning(f"Freqtrade authentication failed: {e}")
            return False

    async def _ensure_auth(self) -> bool:
        """Ensure we have a valid JWT token."""
        if self._jwt_token and time.time() < self._token_expiry:
            return True
        return await self._authenticate()

    async def _api_request(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        json_data: Optional[Dict[str, Any]] = None,
        retry: bool = True,
    ) -> Optional[Any]:
        """Make an authenticated request to the Freqtrade API."""
        if not await self._ensure_auth():
            return None

        session = await self._get_session()
        url = f"{self.api_url}{path}"
        headers = {"Authorization": f"Bearer {self._jwt_token}"}

        try:
            async with session.request(
                method,
                url,
                headers=headers,
                params=params,
                json=json_data,
                timeout=aiohttp.ClientTimeout(total=15),
            ) as resp:
                if resp.status == 401 and retry:
                    # Token expired — re-authenticate and retry once
                    self._jwt_token = None
                    return await self._api_request(method, path, params, json_data, retry=False)
                if resp.status != 200:
                    return None
                return await resp.json()
        except Exception as e:
            logger.warning(f"Freqtrade API request failed ({method} {path}): {e}")
            return None

    async def connect(self) -> bool:
        """Connect to Freqtrade API by authenticating."""
        try:
            result = await self._authenticate()
            if result:
                self._connected = True
                logger.info("Connected to Freqtrade API")
            else:
                logger.warning("Failed to authenticate with Freqtrade API")
            return result
        except Exception as e:
            logger.error(f"Freqtrade connection failed: {e}")
            return False

    async def disconnect(self) -> bool:
        """Disconnect from Freqtrade API."""
        if self._http_session and not self._http_session.closed:
            await self._http_session.close()
        self._jwt_token = None
        self._connected = False
        return True

    # --- WebSocket subscriptions (not supported) ---

    async def subscribe_ticker(self, symbol: str) -> bool:
        logger.warning("FreqtradeConnector does not support WebSocket subscriptions")
        return False

    async def subscribe_orderbook(self, symbol: str, depth: int = 10) -> bool:
        logger.warning("FreqtradeConnector does not support WebSocket subscriptions")
        return False

    async def subscribe_ohlcv(self, symbol: str, timeframe: str = "1m") -> bool:
        logger.warning("FreqtradeConnector does not support WebSocket subscriptions")
        return False

    # --- Data fetching ---

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1m",
        since: Optional[int] = None,
        limit: int = 100,
    ) -> List[OHLCV]:
        """
        Fetch OHLCV data from Freqtrade's internal data store.

        Freqtrade API endpoint: GET /api/v1/ohlcv/{pair}/{timeframe}
        """
        # Normalize symbol to Freqtrade format (e.g., BTC/USDT)
        pair = symbol.replace("-", "/")
        path = f"/api/v1/ohlcv/{pair}/{timeframe}"

        params: Dict[str, Any] = {"limit": limit}
        if since:
            params["since"] = since

        data = await self._api_request("GET", path, params=params)
        if not data:
            return []

        # Freqtrade returns a list of candles: [timestamp, open, high, low, close, volume]
        candles = []
        for item in data[-limit:]:
            ts = int(item[0]) if isinstance(item[0], (int, float)) else int(item[0].timestamp() * 1000)
            candles.append(OHLCV(
                symbol=symbol,
                exchange="freqtrade",
                timestamp=ts,
                open=float(item[1]),
                high=float(item[2]),
                low=float(item[3]),
                close=float(item[4]),
                volume=float(item[5]) if len(item) > 5 else 0.0,
            ))
        return candles

    async def fetch_ticker(self, symbol: str) -> Optional[Tick]:
        """
        Fetch current ticker from Freqtrade.

        Freqtrade API endpoint: GET /api/v1/ticker/{pair}
        """
        pair = symbol.replace("-", "/")
        path = f"/api/v1/ticker/{pair}"

        data = await self._api_request("GET", path)
        if not data:
            return None

        return Tick(
            symbol=symbol,
            exchange="freqtrade",
            timestamp=int(time.time() * 1000),
            bid=float(data.get("bid", 0)),
            ask=float(data.get("ask", 0)),
            last_price=float(data.get("last", 0)),
            volume=float(data.get("volume", 0)),
            bid_size=0.0,
            ask_size=0.0,
        )

    async def fetch_orderbook(self, symbol: str, depth: int = 10) -> OrderBook:
        raise NotImplementedError(
            "FreqtradeConnector does not support order book queries. "
            "Use exchange-specific connectors for order book data."
        )

    async def get_balance(self) -> Dict[str, float]:
        """
        Fetch account balance from Freqtrade.

        Freqtrade API endpoint: GET /api/v1/balance
        """
        data = await self._api_request("GET", "/api/v1/balance")
        if not data:
            return {}

        balances: Dict[str, float] = {}
        for entry in data:
            currency = entry.get("currency", "")
            total = float(entry.get("total", 0))
            if total > 0:
                balances[currency] = total
        return balances

    async def get_positions(self) -> List[Dict[str, Any]]:
        """
        Fetch open trades (positions) from Freqtrade.

        Freqtrade API endpoint: GET /api/v1/status
        """
        data = await self._api_request("GET", "/api/v1/status")
        if not data:
            return []

        positions = []
        for trade in data:
            positions.append({
                "symbol": trade.get("pair", ""),
                "side": "long" if float(trade.get("current_rate", 0)) >= float(trade.get("open_rate", 0)) else "short",
                "amount": float(trade.get("amount", 0)),
                "entry_price": float(trade.get("open_rate", 0)),
                "current_price": float(trade.get("current_rate", 0)),
                "unrealized_pnl": float(trade.get("profit_abs", 0)),
                "unrealized_pnl_pct": float(trade.get("profit", 0)) * 100,
                "stoploss": float(trade.get("stop_loss", 0)),
                "timeframe": trade.get("timeframe", ""),
                "strategy": trade.get("strategy", ""),
                "open_date": trade.get("open_date", ""),
            })
        return positions

    async def place_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        quantity: float,
        price: Optional[float] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Place an order via Freqtrade's force entry/exit API.

        Freqtrade API endpoints:
          POST /api/v1/forceentry  (open a new trade)
          POST /api/v1/forcesell   (close an existing trade)

        NOTE: This is a convenience bridge. For production trading,
        use ExchangeClient directly for more control over order parameters.
        """
        if side.lower() == "buy":
            path = "/api/v1/forceentry"
            payload = {
                "pair": symbol.replace("-", "/"),
                "side": "long",
                "order_type": order_type,
            }
            if price:
                payload["limit_price"] = price
        elif side.lower() == "sell":
            path = "/api/v1/forcesell"
            payload = {
                "pair": symbol.replace("-", "/"),
                "amount": quantity,
            }
            if params and "trade_id" in params:
                payload["tradeid"] = params["trade_id"]
        else:
            raise ValueError(f"Unsupported side: {side}")

        result = await self._api_request("POST", path, json_data=payload)
        if result:
            return {"status": "submitted", "response": result}
        return {"status": "failed"}

    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        raise NotImplementedError(
            "FreqtradeConnector does not support direct order cancellation. "
            "Use ExchangeClient or Freqtrade's own API for order management."
        )

    async def get_order_status(
        self, order_id: str, symbol: str
    ) -> Dict[str, Any]:
        raise NotImplementedError(
            "FreqtradeConnector does not support order status queries. "
            "Use ExchangeClient for order status."
        )

    # --- Freqtrade-specific convenience methods ---

    async def get_trades(self, limit: int = 20) -> List[Dict[str, Any]]:
        """
        Fetch recent trade history from Freqtrade.

        Freqtrade API endpoint: GET /api/v1/trades
        """
        data = await self._api_request(
            "GET", "/api/v1/trades", params={"limit": limit}
        )
        return data if data else []

    async def get_profit(self) -> Optional[Dict[str, Any]]:
        """
        Fetch overall profit summary from Freqtrade.

        Freqtrade API endpoint: GET /api/v1/profit
        """
        return await self._api_request("GET", "/api/v1/profit")

    async def get_whitelist(self) -> List[str]:
        """
        Fetch the current pair whitelist from Freqtrade.

        Freqtrade API endpoint: GET /api/v1/whitelist
        """
        data = await self._api_request("GET", "/api/v1/whitelist")
        if data:
            return data.get("whitelist", [])
        return []

    async def get_blacklist(self) -> List[str]:
        """
        Fetch the current pair blacklist from Freqtrade.

        Freqtrade API endpoint: GET /api/v1/blacklist
        """
        data = await self._api_request("GET", "/api/v1/blacklist")
        if data:
            return data.get("blacklist", [])
        return []

    async def get_locks(self) -> List[Dict[str, Any]]:
        """
        Fetch locked pairs from Freqtrade (pairs temporarily disabled).

        Freqtrade API endpoint: GET /api/v1/locks
        """
        data = await self._api_request("GET", "/api/v1/locks")
        return data if data else []

    async def get_config(self) -> Optional[Dict[str, Any]]:
        """
        Fetch Freqtrade's runtime configuration.

        Freqtrade API endpoint: GET /api/v1/show_config
        """
        return await self._api_request("GET", "/api/v1/show_config")

    async def get_logs(self, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Fetch recent Freqtrade log entries.

        Freqtrade API endpoint: GET /api/v1/logs
        """
        data = await self._api_request(
            "GET", "/api/v1/logs", params={"limit": limit}
        )
        return data if data else []

    async def get_daily_stats(self, days: int = 7) -> Optional[Dict[str, Any]]:
        """
        Fetch daily profit/loss statistics from Freqtrade.

        Freqtrade API endpoint: GET /api/v1/daily
        """
        return await self._api_request(
            "GET", "/api/v1/daily", params={"days": days}
        )

    async def get_pair_candles(
        self,
        pair: str,
        timeframe: str = "1h",
        limit: int = 500,
    ) -> Optional[List[Dict[str, Any]]]:
        """
        Fetch raw candle data for a specific pair from Freqtrade's data store.

        This is an alternative to fetch_ohlcv that returns raw dict data
        including additional fields like `date` as ISO string.

        Freqtrade API endpoint: GET /api/v1/candles/{pair}/{timeframe}
        """
        path = f"/api/v1/candles/{pair}/{timeframe}"
        return await self._api_request(
            "GET", path, params={"limit": limit}
        )

    async def get_status(self) -> Dict[str, Any]:
        """Get connector status."""
        base = super().get_status()
        base["api_url"] = self.api_url
        base["authenticated"] = self._jwt_token is not None
        return base
