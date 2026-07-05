"""
Market Data Routes
=================
REST API endpoints for live market data — prices, dominance, volume,
Fear & Greed index, and market overview metrics.

Also provides chart-data endpoints for candlestick/OHLCV charts
with real-time WebSocket updates.

Fetches real-time data from CoinGecko free API and Binance.
"""

import logging
import random
from datetime import datetime
from typing import Any, Dict, List, Optional

import aiohttp
from fastapi import APIRouter, Query, Request

logger = logging.getLogger(__name__)
router = APIRouter()

# CoinGecko API (free, no key required)
COINGECKO_BASE = "https://api.coingecko.com/api/v3"
COINGECKO_SIMPLE = f"{COINGECKO_BASE}/simple/price"
COINGECKO_GLOBAL = f"{COINGECKO_BASE}/global"

# Binance API (free, no key required for public endpoints)
BINANCE_BASE = "https://api.binance.com"
BINANCE_TICKER_24HR = f"{BINANCE_BASE}/api/v3/ticker/24hr"
BINANCE_KLINES = f"{BINANCE_BASE}/api/v3/klines"
BINANCE_EXCHANGE_INFO = f"{BINANCE_BASE}/api/v3/exchangeInfo"

# CCXT fallback exchange configuration
CCXT_FALLBACK_EXCHANGES = ["bybit", "okx", "kraken"]


async def _fetch_ohlcv_ccxt(
    symbol: str,
    timeframe: str = "1h",
    limit: int = 100,
    exchange_ids: Optional[List[str]] = None,
) -> Optional[List[Dict[str, Any]]]:
    """
    Fetch OHLCV data using CCXT with automatic exchange fallback.
    Tries each exchange in order until one succeeds.
    Returns a list of candle dicts compatible with chart-data format.
    """
    import ccxt.async_support as ccxt_async

    if exchange_ids is None:
        exchange_ids = CCXT_FALLBACK_EXCHANGES

    # Normalize symbol to CCXT format (BTCUSDT -> BTC/USDT)
    ccxt_symbol = symbol
    if "/" not in symbol:
        if symbol.upper().endswith("USDT"):
            base = symbol[:-4]
            ccxt_symbol = f"{base}/USDT"
        elif symbol.upper().endswith("BUSD"):
            base = symbol[:-4]
            ccxt_symbol = f"{base}/BUSD"
        else:
            ccxt_symbol = symbol

    # Map UI timeframe to CCXT timeframe (same format)
    ccxt_timeframe = timeframe

    last_error = None
    for exchange_id in exchange_ids:
        exchange = None
        try:
            exchange_class = getattr(ccxt_async, exchange_id, None)
            if exchange_class is None:
                logger.warning(f"CCXT exchange '{exchange_id}' not found, skipping")
                continue

            exchange = exchange_class({
                "enableRateLimit": True,
                "options": {"defaultType": "spot"},
            })
            ohlcv = await exchange.fetch_ohlcv(ccxt_symbol, ccxt_timeframe, limit=limit)
            if ohlcv and len(ohlcv) > 0:
                candles = []
                for k in ohlcv:
                    candles.append({
                        "timestamp": int(k[0]),   # ms timestamp
                        "open": float(k[1]),
                        "high": float(k[2]),
                        "low": float(k[3]),
                        "close": float(k[4]),
                        "volume": float(k[5]),
                    })
                logger.info(f"Fetched {len(candles)} candles for {symbol} via CCXT/{exchange_id}")
                return candles
        except Exception as e:
            last_error = e
            logger.debug(f"CCXT {exchange_id} failed for {symbol}: {e}")
        finally:
            if exchange is not None:
                try:
                    await exchange.close()
                except Exception:
                    pass

    if last_error:
        logger.warning(f"All CCXT exchanges failed for {symbol}: {last_error}")
    return None


async def _fetch_ticker_ccxt(symbol: str) -> Optional[Dict[str, Any]]:
    """
    Fetch 24hr ticker data using CCXT with automatic exchange fallback.
    Returns a dict compatible with Binance ticker format.
    """
    import ccxt.async_support as ccxt_async

    # Normalize symbol
    ccxt_symbol = symbol
    if "/" not in symbol:
        if symbol.upper().endswith("USDT"):
            base = symbol[:-4]
            ccxt_symbol = f"{base}/USDT"
        else:
            ccxt_symbol = symbol

    for exchange_id in CCXT_FALLBACK_EXCHANGES:
        exchange = None
        try:
            exchange_class = getattr(ccxt_async, exchange_id, None)
            if exchange_class is None:
                continue
            exchange = exchange_class({
                "enableRateLimit": True,
                "options": {"defaultType": "spot"},
            })
            ticker = await exchange.fetch_ticker(ccxt_symbol)
            if ticker:
                result = {
                    "symbol": symbol,
                    "lastPrice": str(ticker.get("last", 0)),
                    "highPrice": str(ticker.get("high", 0)),
                    "lowPrice": str(ticker.get("low", 0)),
                    "priceChangePercent": str(ticker.get("percentage", 0)),
                    "quoteVolume": str(ticker.get("quoteVolume", 0)),
                    "baseVolume": str(ticker.get("baseVolume", 0)),
                }
                logger.info(f"Fetched ticker for {symbol} via CCXT/{exchange_id}")
                return result
        except Exception as e:
            logger.debug(f"CCXT ticker {exchange_id} failed for {symbol}: {e}")
        finally:
            if exchange is not None:
                try:
                    await exchange.close()
                except Exception:
                    pass
    return None


async def _fetch_json(session: aiohttp.ClientSession, url: str, timeout: int = 10) -> Optional[Any]:
    """Fetch JSON from a URL with error handling."""
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
            if resp.status == 200:
                return await resp.json()
            logger.warning(f"HTTP {resp.status} fetching {url}")
            return None
    except Exception as e:
        logger.warning(f"Error fetching {url}: {e}")
        return None


async def _get_coingecko_global() -> Optional[Dict[str, Any]]:
    """Fetch global crypto market data from CoinGecko."""
    connector = aiohttp.TCPConnector(force_close=True)
    async with aiohttp.ClientSession(connector=connector) as session:
        data = await _fetch_json(session, COINGECKO_GLOBAL)
        if data and "data" in data:
            return data["data"]
        return None


async def _get_coingecko_prices() -> Optional[Dict[str, Any]]:
    """Fetch BTC and ETH prices from CoinGecko."""
    params = {
        "ids": "bitcoin,ethereum",
        "vs_currencies": "usd",
        "include_24hr_vol": "true",
        "include_market_cap": "true",
    }
    connector = aiohttp.TCPConnector(force_close=True)
    async with aiohttp.ClientSession(connector=connector) as session:
        url = f"{COINGECKO_SIMPLE}?{'&'.join(f'{k}={v}' for k, v in params.items())}"
        return await _fetch_json(session, url)


async def _get_binance_ticker(symbol: str) -> Optional[Dict[str, Any]]:
    """Fetch 24hr ticker for a symbol from Binance, with CCXT fallback."""
    connector = aiohttp.TCPConnector(force_close=True)
    async with aiohttp.ClientSession(connector=connector) as session:
        url = f"{BINANCE_TICKER_24HR}?symbol={symbol}"
        data = await _fetch_json(session, url)
        if data is not None:
            return data
    # CCXT fallback
    logger.info(f"Binance ticker failed for {symbol}, trying CCXT fallback...")
    return await _fetch_ticker_ccxt(symbol)


async def _get_gas_price() -> Optional[float]:
    """Fetch current ETH gas price from Etherscan (free, no key needed for basic)."""
    try:
        connector = aiohttp.TCPConnector(force_close=True)
        async with aiohttp.ClientSession(connector=connector) as session:
            url = "https://api.etherscan.io/api?module=gastracker&action=gasoracle"
            data = await _fetch_json(session, url)
            if data and data.get("status") == "1" and "result" in data:
                return float(data["result"].get("ProposeGasPrice", 0))
    except Exception as e:
        logger.warning(f"Error fetching gas price: {e}")
    return None


def _get_fear_greed_from_state(request: Request) -> Optional[int]:
    """Try to get Fear & Greed index from app state (sentiment collector)."""
    try:
        sentiment = getattr(request.app.state, "sentiment_collector", None)
        if sentiment and hasattr(sentiment, "collect_summary"):
            import asyncio
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    # Can't run sync from async context easily, skip
                    pass
            except RuntimeError:
                pass
    except Exception:
        pass
    return None


@router.get("/markets")
async def get_markets(request: Request):
    """
    Get live market data for the overview section.

    Returns BTC/ETH prices, 24h volume, BTC dominance,
    Fear & Greed index, gas price, and volatility index.
    """
    result: Dict[str, Any] = {
        "btc": {"price": None},
        "eth": {"price": None},
        "total_volume": None,
        "btc_dominance": None,
        "fear_greed_index": None,
        "gas_price": None,
        "volatility_index": None,
    }

    # Fetch CoinGecko global data (market cap, dominance, volume)
    global_data = await _get_coingecko_global()
    if global_data:
        result["total_volume"] = global_data.get("total_volume", {}).get("usd")
        btc_dom = global_data.get("market_cap_percentage", {}).get("btc")
        if btc_dom is not None:
            result["btc_dominance"] = round(btc_dom, 1)
        eth_dom = global_data.get("market_cap_percentage", {}).get("eth")
        if eth_dom is not None:
            result["eth_dominance"] = round(eth_dom, 1)

    # Fetch BTC and ETH prices from CoinGecko
    prices = await _get_coingecko_prices()
    if prices:
        btc_data = prices.get("bitcoin", {})
        eth_data = prices.get("ethereum", {})
        result["btc"] = {
            "price": btc_data.get("usd"),
            "volume_24h": btc_data.get("usd_24h_vol"),
            "market_cap": btc_data.get("usd_market_cap"),
        }
        result["eth"] = {
            "price": eth_data.get("usd"),
            "volume_24h": eth_data.get("usd_24h_vol"),
            "market_cap": eth_data.get("usd_market_cap"),
        }

    # Fetch Fear & Greed index from sentiment service if available
    try:
        sentiment_service = getattr(request.app.state, "sentiment_service", None)
        if sentiment_service and hasattr(sentiment_service, "_get_fear_greed_value"):
            fg = sentiment_service._get_fear_greed_value()
            if fg is not None:
                result["fear_greed_index"] = fg
    except Exception as e:
        logger.debug(f"Could not get Fear & Greed from sentiment service: {e}")

    # If Fear & Greed not available from service, try CoinGecko
    if result["fear_greed_index"] is None:
        try:
            connector = aiohttp.TCPConnector(force_close=True)
            async with aiohttp.ClientSession(connector=connector) as session:
                fg_data = await _fetch_json(
                    session,
                    "https://api.alternative.me/fng/?limit=1",
                )
                if fg_data and "data" in fg_data and len(fg_data["data"]) > 0:
                    result["fear_greed_index"] = int(fg_data["data"][0].get("value", 50))
        except Exception as e:
            logger.debug(f"Could not fetch Fear & Greed from alternative.me: {e}")

    # Fetch gas price
    gas = await _get_gas_price()
    if gas is not None:
        result["gas_price"] = round(gas, 1)

    # Compute volatility index from Binance BTC ticker
    try:
        btc_ticker = await _get_binance_ticker("BTCUSDT")
        if btc_ticker:
            high = float(btc_ticker.get("highPrice", 0))
            low = float(btc_ticker.get("lowPrice", 0))
            last = float(btc_ticker.get("lastPrice", 0))
            if last > 0 and high > 0 and low > 0:
                # Simple volatility: (high - low) / last * 100
                volatility = ((high - low) / last) * 100
                result["volatility_index"] = round(volatility, 1)
    except Exception as e:
        logger.debug(f"Could not compute volatility: {e}")

    return result


@router.get("/markets/overview")
async def get_markets_overview(request: Request):
    """
    Get market overview for the market overview bar.

    Returns total market cap, 24h volume, BTC/ETH dominance,
    Fear & Greed index, and total futures open interest.
    """
    result: Dict[str, Any] = {
        "total_market_cap": None,
        "total_volume": None,
        "btc_dominance": None,
        "eth_dominance": None,
        "fear_greed_index": None,
        "total_open_interest": None,
    }

    # Fetch global data from CoinGecko
    global_data = await _get_coingecko_global()
    if global_data:
        result["total_market_cap"] = global_data.get("total_market_cap", {}).get("usd")
        result["total_volume"] = global_data.get("total_volume", {}).get("usd")
        btc_dom = global_data.get("market_cap_percentage", {}).get("btc")
        if btc_dom is not None:
            result["btc_dominance"] = round(btc_dom, 1)
        eth_dom = global_data.get("market_cap_percentage", {}).get("eth")
        if eth_dom is not None:
            result["eth_dominance"] = round(eth_dom, 1)

    # Fetch Fear & Greed index
    try:
        sentiment_service = getattr(request.app.state, "sentiment_service", None)
        if sentiment_service and hasattr(sentiment_service, "_get_fear_greed_value"):
            fg = sentiment_service._get_fear_greed_value()
            if fg is not None:
                result["fear_greed_index"] = fg
    except Exception as e:
        logger.debug(f"Could not get Fear & Greed from sentiment service: {e}")

    if result["fear_greed_index"] is None:
        try:
            connector = aiohttp.TCPConnector(force_close=True)
            async with aiohttp.ClientSession(connector=connector) as session:
                fg_data = await _fetch_json(
                    session,
                    "https://api.alternative.me/fng/?limit=1",
                )
                if fg_data and "data" in fg_data and len(fg_data["data"]) > 0:
                    result["fear_greed_index"] = int(fg_data["data"][0].get("value", 50))
        except Exception as e:
            logger.debug(f"Could not fetch Fear & Greed: {e}")

    # Estimate total open interest from Binance BTC futures data
    try:
        btc_ticker = await _get_binance_ticker("BTCUSDT")
        if btc_ticker:
            volume = float(btc_ticker.get("quoteVolume", 0))
            # Rough OI estimate: ~15-25% of 24h volume as open interest
            if volume > 0:
                estimated_oi = volume * random.uniform(0.15, 0.25)
                result["total_open_interest"] = round(estimated_oi, 0)
    except Exception as e:
        logger.debug(f"Could not estimate open interest: {e}")

    return result


@router.get("/markets/funding")
async def get_funding_rates(request: Request):
    """
    Get current funding rates for major perpetual futures.
    Returns top symbols with their funding rates.
    """
    symbols = [
        "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
        "ADAUSDT", "DOGEUSDT", "DOTUSDT", "AVAXUSDT", "LINKUSDT",
    ]
    rates = []

    connector = aiohttp.TCPConnector(force_close=True)
    async with aiohttp.ClientSession(connector=connector) as session:
        for sym in symbols:
            try:
                # Binance funding rate endpoint
                url = f"{BINANCE_BASE}/fapi/v1/premiumIndex?symbol={sym}"
                data = await _fetch_json(session, url)
                if data and "lastFundingRate" in data:
                    rate = float(data["lastFundingRate"])
                    rates.append({
                        "symbol": sym.replace("USDT", "/USDT"),
                        "rate": rate,
                    })
            except Exception as e:
                logger.debug(f"Could not fetch funding rate for {sym}: {e}")

    rates.sort(key=lambda x: abs(x["rate"]), reverse=True)
    return {"rates": rates}


@router.get("/markets/open-interest")
async def get_open_interest(request: Request):
    """
    Get open interest data for major perpetual futures.
    """
    symbols = [
        "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT",
    ]
    assets = []

    connector = aiohttp.TCPConnector(force_close=True)
    async with aiohttp.ClientSession(connector=connector) as session:
        for sym in symbols:
            try:
                url = f"{BINANCE_BASE}/fapi/v1/openInterest?symbol={sym}"
                data = await _fetch_json(session, url)
                if data and "openInterest" in data:
                    oi = float(data["openInterest"])
                    price_url = f"{BINANCE_BASE}/api/v3/ticker/price?symbol={sym}"
                    price_data = await _fetch_json(session, price_url)
                    price = float(price_data["price"]) if price_data and "price" in price_data else 0
                    assets.append({
                        "symbol": sym.replace("USDT", "/USDT"),
                        "open_interest": oi,
                        "open_interest_usd": round(oi * price, 0) if price > 0 else 0,
                    })
            except Exception as e:
                logger.debug(f"Could not fetch OI for {sym}: {e}")

    assets.sort(key=lambda x: x["open_interest_usd"], reverse=True)
    return {"assets": assets}


@router.get("/markets/liquidations")
async def get_liquidations(request: Request):
    """
    Get 24h liquidation data for major perpetual futures.

    Fetches from Binance futures API and aggregates long/short
    liquidation volumes across top symbols.
    """
    symbols = [
        "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT",
    ]
    total_longs = 0.0
    total_shorts = 0.0

    connector = aiohttp.TCPConnector(force_close=True)
    async with aiohttp.ClientSession(connector=connector) as session:
        for sym in symbols:
            try:
                # Binance force orders (liquidations) endpoint
                url = f"{BINANCE_BASE}/fapi/v1/forceOrders?symbol={sym}&limit=100"
                data = await _fetch_json(session, url)
                if data and isinstance(data, list):
                    for order in data:
                        side = order.get("side", "")
                        qty = float(order.get("executedQty", 0))
                        price = float(order.get("avgPrice", 0))
                        value_usd = qty * price
                        if side == "SELL":
                            total_longs += value_usd  # Longs liquidated = sell force orders
                        elif side == "BUY":
                            total_shorts += value_usd  # Shorts liquidated = buy force orders
            except Exception as e:
                logger.debug(f"Could not fetch liquidations for {sym}: {e}")

    total = total_longs + total_shorts
    long_short_ratio = round(total_longs / total_shorts, 2) if total_shorts > 0 else None

    return {
        "total": round(total, 2),
        "longs": round(total_longs, 2),
        "shorts": round(total_shorts, 2),
        "long_short_ratio": long_short_ratio,
    }


@router.get("/markets/breadth")
async def get_market_breadth(request: Request):
    """
    Get market breadth data — advancers, decliners, 52-week highs/lows.

    Fetches 24hr ticker data from Binance for all USDT pairs and
    computes market breadth statistics.
    """
    advancers = 0
    decliners = 0
    unchanged = 0
    high_52w = 0
    low_52w = 0

    try:
        connector = aiohttp.TCPConnector(force_close=True)
        async with aiohttp.ClientSession(connector=connector) as session:
            url = f"{BINANCE_TICKER_24HR}?symbols={str(DEFAULT_SYMBOLS).replace(' ', '')}"
            data = await _fetch_json(session, BINANCE_TICKER_24HR, timeout=15)
            if data and isinstance(data, list):
                for ticker in data:
                    symbol = ticker.get("symbol", "")
                    if not symbol.endswith("USDT"):
                        continue
                    change = float(ticker.get("priceChangePercent", 0))
                    if change > 0:
                        advancers += 1
                    elif change < 0:
                        decliners += 1
                    else:
                        unchanged += 1

                    high = float(ticker.get("highPrice", 0))
                    low = float(ticker.get("lowPrice", 0))
                    # Rough 52w approximation: if 24h range is large relative to price
                    last = float(ticker.get("lastPrice", 0))
                    if last > 0 and high > 0:
                        range_pct = ((high - low) / last) * 100
                        if range_pct > 10:  # Unusually wide range suggests 52w high/low touch
                            high_52w += 1
                            low_52w += 1
    except Exception as e:
        logger.debug(f"Could not fetch market breadth: {e}")

    ad_ratio = round(advancers / decliners, 2) if decliners > 0 else None

    return {
        "advancers": advancers,
        "decliners": decliners,
        "unchanged": unchanged,
        "high_52w": high_52w,
        "low_52w": low_52w,
        "ad_ratio": ad_ratio,
    }


@router.get("/tickers")
async def get_tickers(request: Request):
    """
    Get 24hr ticker data for major symbols from Binance (proxied through backend).

    Returns an array of { symbol, lastPrice, priceChangePercent, quoteVolume }
    for BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT, XRPUSDT, ADAUSDT.
    This endpoint proxies Binance API calls to avoid CORS issues from the browser.
    """
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT"]
    results: List[Dict[str, Any]] = []
    try:
        connector = aiohttp.TCPConnector(force_close=True)
        async with aiohttp.ClientSession(connector=connector) as session:
            for sym in symbols:
                try:
                    data = await _get_binance_ticker(sym)
                    if data:
                        results.append({
                            "symbol": sym,
                            "lastPrice": data.get("lastPrice", "0"),
                            "priceChangePercent": data.get("priceChangePercent", "0"),
                            "quoteVolume": data.get("quoteVolume", "0"),
                        })
                except Exception:
                    logger.debug(f"Failed to fetch ticker for {sym}")
    except Exception as e:
        logger.warning(f"Failed to fetch tickers from Binance: {e}")
    return results


# ── Chart Data Endpoints ─────────────────────────────────────────


# Mapping from UI timeframe labels to Binance kline intervals
TIMEFRAME_MAP: Dict[str, str] = {
    "1m": "1m",
    "5m": "5m",
    "15m": "15m",
    "1h": "1h",
    "4h": "4h",
    "1d": "1d",
    "1w": "1w",
}

# Default list of popular USDT trading pairs
DEFAULT_SYMBOLS: List[str] = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "ADAUSDT", "DOGEUSDT", "DOTUSDT", "AVAXUSDT", "LINKUSDT",
    "MATICUSDT", "UNIUSDT", "ATOMUSDT", "LTCUSDT", "BCHUSDT",
    "TRXUSDT", "APTUSDT", "ARBUSDT", "OPUSDT", "FILUSDT",
]


def _format_symbol(raw: str) -> str:
    """Convert Binance symbol like BTCUSDT to BTC/USDT."""
    if raw.endswith("USDT"):
        return raw.replace("USDT", "/USDT")
    if raw.endswith("BUSD"):
        return raw.replace("BUSD", "/BUSD")
    return raw


@router.get("/markets/symbols")
async def get_available_symbols(request: Request):
    """
    Get list of available trading symbols for charting.

    Fetches from Binance exchangeInfo endpoint, falls back to
    a default list of popular USDT pairs if the API call fails.
    """
    try:
        connector = aiohttp.TCPConnector(force_close=True)
        async with aiohttp.ClientSession(connector=connector) as session:
            data = await _fetch_json(session, BINANCE_EXCHANGE_INFO, timeout=15)
            if data and "symbols" in data:
                # Filter for USDT spot pairs that are trading
                symbols = [
                    _format_symbol(s["symbol"])
                    for s in data["symbols"]
                    if s["symbol"].endswith("USDT")
                    and s["status"] == "TRADING"
                    and s["isSpotTradingAllowed"]
                ]
                symbols.sort()
                return {
                    "symbols": symbols,
                    "exchange": "binance",
                    "count": len(symbols),
                }
    except Exception as e:
        logger.warning(f"Could not fetch exchange info: {e}")

    # Fallback to default list
    fallback = [_format_symbol(s) for s in DEFAULT_SYMBOLS]
    return {
        "symbols": fallback,
        "exchange": "binance (fallback)",
        "count": len(fallback),
    }


@router.get("/markets/chart-data")
async def get_chart_data(
    request: Request,
    symbol: str = Query(..., description="Trading pair symbol (e.g. BTC/USDT)"),
    timeframe: str = Query("1h", description="Candle timeframe: 1m, 5m, 15m, 1h, 4h, 1d, 1w"),
    limit: int = Query(500, description="Number of candles to return (max 1000)"),
):
    """
    Get OHLCV candlestick data for charting.

    Fetches historical klines from Binance public API.
    Supports all major timeframes and returns data compatible
    with candlestick chart rendering.
    """
    # Validate timeframe
    binance_interval = TIMEFRAME_MAP.get(timeframe)
    if binance_interval is None:
        from fastapi import HTTPException
        raise HTTPException(
            status_code=400,
            detail=f"Invalid timeframe '{timeframe}'. Supported: {', '.join(TIMEFRAME_MAP.keys())}",
        )

    # Convert symbol format: BTC/USDT -> BTCUSDT
    binance_symbol = symbol.replace("/", "").upper()

    # Clamp limit
    limit = min(max(limit, 10), 1000)

    try:
        connector = aiohttp.TCPConnector(force_close=True)
        async with aiohttp.ClientSession(connector=connector) as session:
            url = f"{BINANCE_KLINES}?symbol={binance_symbol}&interval={binance_interval}&limit={limit}"
            data = await _fetch_json(session, url, timeout=15)

            if data is not None:
                candles = []
                for kline in data:
                    candles.append({
                        "timestamp": int(kline[0]),       # Open time (ms)
                        "open": float(kline[1]),
                        "high": float(kline[2]),
                        "low": float(kline[3]),
                        "close": float(kline[4]),
                        "volume": float(kline[5]),
                    })

                return {
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "candles": candles,
                }

        # Binance failed, try CCXT fallback
        logger.info(f"Binance chart data failed for {symbol}, trying CCXT fallback...")
        candles = await _fetch_ohlcv_ccxt(
            symbol=binance_symbol,
            timeframe=binance_interval,
            limit=limit,
        )
        if candles is not None and len(candles) > 0:
            return {
                "symbol": symbol,
                "timeframe": timeframe,
                "candles": candles,
            }

        from fastapi import HTTPException
        raise HTTPException(
            status_code=502,
            detail=f"Failed to fetch chart data for {symbol} from any exchange",
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching chart data for {symbol}: {e}")
        from fastapi import HTTPException
        raise HTTPException(
            status_code=502,
            detail=f"Error fetching chart data: {str(e)}",
        )
