"""
CoinGecko Data Connector
========================
Provides market data from CoinGecko's free/public API.
Useful as a fallback when exchange APIs are unreachable, and for
cross-referencing prices, market caps, and volume data.

CoinGecko is a market data aggregator — it does NOT support:
- WebSocket streaming
- Order placement
- Account balance queries

This connector implements the subset of BaseConnector that applies to
market data retrieval (fetch_ohlcv, fetch_ticker).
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

# Mapping from our internal symbol format to CoinGecko API IDs
# CoinGecko uses lowercase IDs like "bitcoin", "ethereum"
SYMBOL_TO_COINGECKO_ID: Dict[str, str] = {
    "BTC/USDT": "bitcoin",
    "BTC/USD": "bitcoin",
    "ETH/USDT": "ethereum",
    "ETH/USD": "ethereum",
    "SOL/USDT": "solana",
    "SOL/USD": "solana",
    "BNB/USDT": "binancecoin",
    "BNB/USD": "binancecoin",
    "AVAX/USDT": "avalanche-2",
    "AVAX/USD": "avalanche-2",
    "DOGE/USDT": "dogecoin",
    "DOGE/USD": "dogecoin",
    "XRP/USDT": "ripple",
    "XRP/USD": "ripple",
    "ADA/USDT": "cardano",
    "ADA/USD": "cardano",
    "DOT/USDT": "polkadot",
    "DOT/USD": "polkadot",
    "MATIC/USDT": "matic-network",
    "MATIC/USD": "matic-network",
    "LINK/USDT": "chainlink",
    "LINK/USD": "chainlink",
    "UNI/USDT": "uniswap",
    "UNI/USD": "uniswap",
    "ATOM/USDT": "cosmos",
    "ATOM/USD": "cosmos",
    "NEAR/USDT": "near",
    "NEAR/USD": "near",
    "OP/USDT": "optimism",
    "OP/USD": "optimism",
    "ARB/USDT": "arbitrum",
    "ARB/USD": "arbitrum",
}

# CoinGecko timeframe to "days" parameter mapping
TIMEFRAME_TO_DAYS = {
    "1m": 1,      # 1 day of minutely data
    "5m": 1,      # 1 day
    "15m": 1,     # 1 day
    "1h": 30,     # 30 days of hourly
    "4h": 30,     # 30 days
    "1d": 90,     # 90 days of daily
}

# CoinGecko candle duration in minutes
TIMEFRAME_TO_CANDLE_MINUTES = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "1h": 60,
    "4h": 240,
    "1d": 1440,
}


class CoinGeckoConnector(BaseConnector):
    """
    CoinGecko market data connector.

    Provides OHLCV and ticker data via the CoinGecko public REST API.
    Does NOT support WebSocket streaming, order placement, or account queries.

    Rate limit: 10-30 calls/minute on the free tier (no API key needed).
    """

    def __init__(
        self,
        api_key: str = "",
        config: Optional[Dict[str, Any]] = None,
    ):
        # CoinGecko is not an exchange — pass empty secret, testnet=False
        super().__init__("coingecko", api_key, "", False, config)

        self.rest_endpoint = self.config.get(
            "rest_endpoint", "https://api.coingecko.com/api/v3"
        )
        self._http_session: Optional[aiohttp.ClientSession] = None
        self._request_count: int = 0
        self._rate_limit_reset: float = 0.0
        self._max_calls_per_minute = self.config.get("rate_limit", 30)

    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create the HTTP session."""
        if self._http_session is None or self._http_session.closed:
            self._http_session = aiohttp.ClientSession(
                headers={"Accept": "application/json"}
            )
        return self._http_session

    async def _rate_limit_wait(self):
        """Wait if we're approaching the rate limit."""
        now = time.time()
        if now < self._rate_limit_reset:
            wait = self._rate_limit_reset - now
            logger.debug("CoinGecko rate limit: waiting %.1fs", wait)
            await asyncio.sleep(wait)

        self._request_count += 1
        if self._request_count >= self._max_calls_per_minute:
            self._rate_limit_reset = now + 60.0
            self._request_count = 0

    async def connect(self) -> bool:
        """Establish connection (creates HTTP session)."""
        try:
            session = await self._get_session()
            # Test connectivity with a simple ping
            async with session.get(
                f"{self.rest_endpoint}/ping", timeout=aiohttp.ClientTimeout(total=10)
            ) as resp:
                if resp.status == 200:
                    self._connected = True
                    logger.info("CoinGecko connector connected")
                    return True
                logger.warning(
                    "CoinGecko ping returned %d", resp.status
                )
                return False
        except Exception as e:
            logger.warning("CoinGecko connect failed: %s", str(e))
            return False

    async def disconnect(self) -> bool:
        """Close the HTTP session."""
        if self._http_session and not self._http_session.closed:
            await self._http_session.close()
        self._connected = False
        logger.info("CoinGecko connector disconnected")
        return True

    async def subscribe_ticker(self, symbol: str) -> bool:
        """CoinGecko does not support WebSocket — ticker is fetched via REST."""
        logger.debug(
            "CoinGecko: ticker subscription not supported (use fetch_ticker instead)"
        )
        return False

    async def subscribe_orderbook(self, symbol: str, depth: int = 10) -> bool:
        """CoinGecko does not support order book subscriptions."""
        return False

    async def subscribe_ohlcv(self, symbol: str, timeframe: str = "1m") -> bool:
        """CoinGecko does not support WebSocket — OHLCV is fetched via REST."""
        return False

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1m",
        since: Optional[int] = None,
        limit: int = 100,
    ) -> List[OHLCV]:
        """
        Fetch historical OHLCV data from CoinGecko.

        Args:
            symbol: Trading pair (e.g., "BTC/USDT")
            timeframe: Candle timeframe ("1m", "5m", "15m", "1h", "4h", "1d")
            since: Start timestamp in milliseconds (ignored — CoinGecko uses days)
            limit: Maximum number of candles

        Returns:
            List of OHLCV objects
        """
        coin_id = SYMBOL_TO_COINGECKO_ID.get(symbol)
        if not coin_id:
            logger.warning("CoinGecko: unknown symbol %s", symbol)
            return []

        await self._rate_limit_wait()
        session = await self._get_session()

        # CoinGecko's /coins/{id}/ohlc endpoint returns candles
        # The 'days' parameter determines how far back to go
        days = TIMEFRAME_TO_DAYS.get(timeframe, 1)

        url = f"{self.rest_endpoint}/coins/{coin_id}/ohlc"
        params: Dict[str, Any] = {
            "vs_currency": "usd",
            "days": str(days),
        }

        try:
            async with session.get(
                url, params=params, timeout=aiohttp.ClientTimeout(total=15)
            ) as resp:
                if resp.status != 200:
                    logger.warning(
                        "CoinGecko OHLCV returned %d for %s", resp.status, symbol
                    )
                    return []

                data = await resp.json()

            # CoinGecko returns [[timestamp_ms, open, high, low, close], ...]
            candles = []
            for item in data[-limit:]:  # Take the most recent `limit` candles
                ts = int(item[0])
                ohlcv = OHLCV(
                    symbol=symbol,
                    exchange="coingecko",
                    timestamp=ts,
                    open=float(item[1]),
                    high=float(item[2]),
                    low=float(item[3]),
                    close=float(item[4]),
                    volume=0.0,  # CoinGecko OHLC endpoint doesn't include volume
                )
                candles.append(ohlcv)

            logger.debug(
                "CoinGecko: fetched %d OHLCV candles for %s (%s)",
                len(candles),
                symbol,
                timeframe,
            )
            return candles

        except asyncio.TimeoutError:
            logger.warning("CoinGecko OHLCV timeout for %s", symbol)
            return []
        except Exception as e:
            logger.warning(
                "CoinGecko OHLCV fetch failed for %s: %s", symbol, str(e)
            )
            return []

    async def fetch_ticker(self, symbol: str) -> Optional[Tick]:
        """
        Fetch current price data from CoinGecko.

        Args:
            symbol: Trading pair (e.g., "BTC/USDT")

        Returns:
            Tick object with current price data, or None on failure
        """
        coin_id = SYMBOL_TO_COINGECKO_ID.get(symbol)
        if not coin_id:
            logger.warning("CoinGecko: unknown symbol %s", symbol)
            return None

        await self._rate_limit_wait()
        session = await self._get_session()

        url = f"{self.rest_endpoint}/simple/price"
        params: Dict[str, Any] = {
            "ids": coin_id,
            "vs_currencies": "usd",
            "include_24hr_vol": "true",
            "include_24hr_change": "true",
            "include_market_cap": "true",
        }

        try:
            async with session.get(
                url, params=params, timeout=aiohttp.ClientTimeout(total=10)
            ) as resp:
                if resp.status != 200:
                    logger.warning(
                        "CoinGecko ticker returned %d for %s", resp.status, symbol
                    )
                    return None

                data = await resp.json()

            coin_data = data.get(coin_id, {})
            price = coin_data.get("usd", 0.0)
            volume_24h = coin_data.get("usd_24h_vol", 0.0)

            tick = Tick(
                symbol=symbol,
                exchange="coingecko",
                timestamp=int(time.time() * 1000),
                bid=price * 0.999,  # Estimate bid/ask from last price
                ask=price * 1.001,
                last_price=price,
                volume=volume_24h,
                bid_size=0.0,
                ask_size=0.0,
            )
            return tick

        except asyncio.TimeoutError:
            logger.warning("CoinGecko ticker timeout for %s", symbol)
            return None
        except Exception as e:
            logger.warning(
                "CoinGecko ticker fetch failed for %s: %s", symbol, str(e)
            )
            return None

    async def fetch_orderbook(self, symbol: str, depth: int = 10) -> OrderBook:
        """CoinGecko does not provide order book data."""
        raise NotImplementedError("CoinGecko does not support order book queries")

    async def get_balance(self) -> Dict[str, float]:
        """CoinGecko does not support account queries."""
        raise NotImplementedError("CoinGecko does not support balance queries")

    async def get_positions(self) -> List[Dict[str, Any]]:
        """CoinGecko does not support account queries."""
        raise NotImplementedError("CoinGecko does not support position queries")

    async def place_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        quantity: float,
        price: Optional[float] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """CoinGecko does not support order placement."""
        raise NotImplementedError("CoinGecko does not support order placement")

    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        """CoinGecko does not support order management."""
        raise NotImplementedError("CoinGecko does not support order cancellation")

    async def get_order_status(self, order_id: str, symbol: str) -> Dict[str, Any]:
        """CoinGecko does not support order management."""
        raise NotImplementedError("CoinGecko does not support order status queries")

    async def get_market_data(
        self, symbol: str
    ) -> Optional[Dict[str, Any]]:
        """
        Fetch enriched market data from CoinGecko (market cap, volume, change, etc.).

        Args:
            symbol: Trading pair (e.g., "BTC/USDT")

        Returns:
            Dict with market data or None on failure
        """
        coin_id = SYMBOL_TO_COINGECKO_ID.get(symbol)
        if not coin_id:
            return None

        await self._rate_limit_wait()
        session = await self._get_session()

        url = f"{self.rest_endpoint}/coins/{coin_id}"
        params: Dict[str, Any] = {
            "localization": "false",
            "tickers": "false",
            "community_data": "false",
            "developer_data": "false",
            "sparkline": "false",
        }

        try:
            async with session.get(
                url, params=params, timeout=aiohttp.ClientTimeout(total=15)
            ) as resp:
                if resp.status != 200:
                    return None
                data = await resp.json()

            market_data = data.get("market_data", {})
            return {
                "symbol": symbol,
                "exchange": "coingecko",
                "current_price": market_data.get("current_price", {}).get("usd"),
                "market_cap": market_data.get("market_cap", {}).get("usd"),
                "market_cap_rank": data.get("market_cap_rank"),
                "total_volume": market_data.get("total_volume", {}).get("usd"),
                "high_24h": market_data.get("high_24h", {}).get("usd"),
                "low_24h": market_data.get("low_24h", {}).get("usd"),
                "price_change_24h": market_data.get("price_change_24h"),
                "price_change_percentage_24h": market_data.get(
                    "price_change_percentage_24h"
                ),
                "market_cap_change_24h": market_data.get("market_cap_change_24h"),
                "circulating_supply": market_data.get("circulating_supply"),
                "total_supply": market_data.get("total_supply"),
                "max_supply": market_data.get("max_supply"),
                "ath": market_data.get("ath", {}).get("usd"),
                "ath_date": market_data.get("ath_date", {}).get("usd"),
                "atl": market_data.get("atl", {}).get("usd"),
            }
        except Exception as e:
            logger.warning(
                "CoinGecko market data fetch failed for %s: %s", symbol, str(e)
            )
            return None

    async def get_top_coins(
        self, limit: int = 50, vs_currency: str = "usd"
    ) -> List[Dict[str, Any]]:
        """
        Fetch top cryptocurrencies by market cap.

        Args:
            limit: Number of coins to return (max 250)
            vs_currency: Quote currency

        Returns:
            List of coin data dicts
        """
        await self._rate_limit_wait()
        session = await self._get_session()

        url = f"{self.rest_endpoint}/coins/markets"
        params: Dict[str, Any] = {
            "vs_currency": vs_currency,
            "order": "market_cap_desc",
            "per_page": min(limit, 250),
            "page": 1,
            "sparkline": "false",
        }

        try:
            async with session.get(
                url, params=params, timeout=aiohttp.ClientTimeout(total=15)
            ) as resp:
                if resp.status != 200:
                    logger.warning(
                        "CoinGecko top coins returned %d", resp.status
                    )
                    return []
                return await resp.json()
        except Exception as e:
            logger.warning("CoinGecko top coins fetch failed: %s", str(e))
            return []

    async def get_global_data(self) -> Optional[Dict[str, Any]]:
        """
        Fetch global cryptocurrency market data.

        Returns:
            Dict with global market data or None on failure
        """
        await self._rate_limit_wait()
        session = await self._get_session()

        url = f"{self.rest_endpoint}/global"

        try:
            async with session.get(
                url, timeout=aiohttp.ClientTimeout(total=10)
            ) as resp:
                if resp.status != 200:
                    return None
                data = await resp.json()

            global_data = data.get("data", {})
            return {
                "active_cryptocurrencies": global_data.get(
                    "active_cryptocurrencies"
                ),
                "total_market_cap": global_data.get("total_market_cap", {}).get(
                    "usd"
                ),
                "total_volume": global_data.get("total_volume", {}).get("usd"),
                "btc_dominance": global_data.get("market_cap_percentage", {}).get(
                    "btc"
                ),
                "eth_dominance": global_data.get("market_cap_percentage", {}).get(
                    "eth"
                ),
                "market_cap_change_percentage_24h_usd": global_data.get(
                    "market_cap_change_percentage_24h_usd"
                ),
            }
        except Exception as e:
            logger.warning("CoinGecko global data fetch failed: %s", str(e))
            return None
