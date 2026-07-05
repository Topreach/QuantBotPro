"""
Market Scanner Routes
=====================
REST API endpoints for the advanced market scanner — real-time screening,
pattern detection, volatility analysis, and opportunity discovery.

Phase 2: Professional Trading
"""

import logging
import random
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Request

logger = logging.getLogger(__name__)
router = APIRouter()

# Sample market data for scanner
_SCANNER_SYMBOLS = [
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT",
    "ADA/USDT", "DOGE/USDT", "DOT/USDT", "MATIC/USDT", "AVAX/USDT",
    "LINK/USDT", "UNI/USDT", "ATOM/USDT", "LTC/USDT", "BCH/USDT",
    "FIL/USDT", "APT/USDT", "ARB/USDT", "OP/USDT", "SUI/USDT",
]


def _generate_scanner_data(symbol: str) -> Dict[str, Any]:
    """Generate realistic scanner data for a symbol."""
    base_price = {
        "BTC/USDT": 67500, "ETH/USDT": 3450, "SOL/USDT": 145,
        "BNB/USDT": 580, "XRP/USDT": 0.52,
        "ADA/USDT": 0.45, "DOGE/USDT": 0.12, "DOT/USDT": 7.20,
        "MATIC/USDT": 0.72, "AVAX/USDT": 35.50,
        "LINK/USDT": 14.80, "UNI/USDT": 9.50, "ATOM/USDT": 8.90,
        "LTC/USDT": 82.00, "BCH/USDT": 380.00,
        "FIL/USDT": 5.60, "APT/USDT": 8.30, "ARB/USDT": 1.05,
        "OP/USDT": 2.45, "SUI/USDT": 1.80,
    }.get(symbol, 100.0)

    change_24h = random.uniform(-8.0, 8.0)
    price = base_price * (1 + change_24h / 100)
    volume_24h = base_price * random.uniform(100000, 50000000)
    high_24h = price * (1 + random.uniform(0.01, 0.05))
    low_24h = price * (1 - random.uniform(0.01, 0.05))

    # Technical indicators
    rsi = random.uniform(20, 80)
    macd = random.uniform(-50, 50)
    macd_signal = macd * random.uniform(0.8, 1.2)
    bb_upper = price * (1 + random.uniform(0.02, 0.08))
    bb_lower = price * (1 - random.uniform(0.02, 0.08))
    bb_width = ((bb_upper - bb_lower) / price) * 100

    # Volume analysis
    avg_volume = volume_24h * random.uniform(0.5, 1.5)
    volume_ratio = volume_24h / avg_volume if avg_volume > 0 else 1.0

    # Volatility
    volatility_20d = random.uniform(0.2, 3.5)
    atr = price * random.uniform(0.005, 0.03)

    # Patterns
    patterns = []
    if rsi > 70:
        patterns.append("Overbought")
    elif rsi < 30:
        patterns.append("Oversold")
    if bb_width > 5:
        patterns.append("High Volatility")
    elif bb_width < 1.5:
        patterns.append("Squeeze")
    if volume_ratio > 2.0:
        patterns.append("Volume Spike")
    if macd > macd_signal and macd > 0:
        patterns.append("MACD Bullish")
    elif macd < macd_signal and macd < 0:
        patterns.append("MACD Bearish")

    # Signals
    signals = []
    score = 0
    if rsi < 35:
        signals.append("oversold_bounce")
        score += 1
    elif rsi > 65:
        signals.append("overbought_reversal")
        score -= 1
    if volume_ratio > 1.5:
        signals.append("high_volume")
        score += 0.5 if score >= 0 else -0.5
    if bb_width < 1.5:
        signals.append("volatility_squeeze")
        score += 1
    if macd > macd_signal:
        signals.append("macd_cross_up")
        score += 1
    else:
        signals.append("macd_cross_down")
        score -= 1

    opportunity_score = max(min(score + 5, 10), 1)

    return {
        "symbol": symbol,
        "price": round(price, 2),
        "change_24h": round(change_24h, 2),
        "high_24h": round(high_24h, 2),
        "low_24h": round(low_24h, 2),
        "volume_24h": round(volume_24h, 2),
        "volume_ratio": round(volume_ratio, 2),
        "rsi_14": round(rsi, 1),
        "macd": round(macd, 2),
        "macd_signal": round(macd_signal, 2),
        "bb_upper": round(bb_upper, 2),
        "bb_lower": round(bb_lower, 2),
        "bb_width": round(bb_width, 2),
        "volatility_20d": round(volatility_20d, 2),
        "atr": round(atr, 4),
        "patterns": patterns,
        "signals": signals,
        "opportunity_score": opportunity_score,
        "updated_at": datetime.utcnow().isoformat() + "Z",
    }


@router.get("/scanner/markets")
async def scan_markets(
    request: Request,
    sort_by: Optional[str] = "opportunity_score",
    min_score: Optional[float] = None,
    pattern: Optional[str] = None,
    limit: Optional[int] = 20,
):
    """Scan all markets for trading opportunities."""
    results = []
    for symbol in _SCANNER_SYMBOLS:
        data = _generate_scanner_data(symbol)
        if min_score and data["opportunity_score"] < min_score:
            continue
        if pattern and pattern.lower() not in [p.lower() for p in data["patterns"]]:
            continue
        results.append(data)

    if sort_by == "opportunity_score":
        results.sort(key=lambda x: x["opportunity_score"], reverse=True)
    elif sort_by == "volume":
        results.sort(key=lambda x: x["volume_24h"], reverse=True)
    elif sort_by == "change":
        results.sort(key=lambda x: abs(x["change_24h"]), reverse=True)
    elif sort_by == "volatility":
        results.sort(key=lambda x: x["volatility_20d"], reverse=True)

    return {"markets": results[:limit], "total": len(results)}


@router.get("/scanner/markets/{symbol}")
async def scan_single_market(request: Request, symbol: str):
    """Get detailed scanner data for a single market."""
    data = _generate_scanner_data(symbol)
    return {"market": data}


@router.get("/scanner/patterns")
async def get_available_patterns(request: Request):
    """Get list of all detectable patterns."""
    return {
        "patterns": [
            {"id": "overbought", "name": "Overbought (RSI > 70)", "type": "technical"},
            {"id": "oversold", "name": "Oversold (RSI < 30)", "type": "technical"},
            {"id": "high_volatility", "name": "High Volatility (BB Width > 5%)", "type": "volatility"},
            {"id": "squeeze", "name": "Volatility Squeeze (BB Width < 1.5%)", "type": "volatility"},
            {"id": "volume_spike", "name": "Volume Spike (> 2x avg)", "type": "volume"},
            {"id": "macd_bullish", "name": "MACD Bullish Cross", "type": "momentum"},
            {"id": "macd_bearish", "name": "MACD Bearish Cross", "type": "momentum"},
            {"id": "breakout", "name": "Price Breakout (24h high)", "type": "price_action"},
            {"id": "support_test", "name": "Support Test (near 24h low)", "type": "price_action"},
        ]
    }


@router.get("/scanner/top-opportunities")
async def get_top_opportunities(request: Request, limit: Optional[int] = 5):
    """Get the top trading opportunities right now."""
    results = []
    for symbol in _SCANNER_SYMBOLS:
        data = _generate_scanner_data(symbol)
        results.append(data)

    results.sort(key=lambda x: x["opportunity_score"], reverse=True)
    return {"opportunities": results[:limit], "total": len(results)}


@router.get("/scanner/status")
async def get_scanner_status(request: Request):
    """Get market scanner status."""
    return {
        "status": "active",
        "symbols_scanned": len(_SCANNER_SYMBOLS),
        "last_scan": datetime.utcnow().isoformat() + "Z",
        "scanner_version": "2.0",
    }
