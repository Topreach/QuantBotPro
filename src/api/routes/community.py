"""
Community Routes
================
REST API endpoints for the Community tab — chat messages, shared signals,
leaderboard, and discussions.
"""

import logging
import time
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Query, Request

logger = logging.getLogger(__name__)
router = APIRouter()


# In-memory message store (in production, use a database)
_messages: Dict[str, List[Dict[str, Any]]] = {
    "general": [
        {"author": "QuantBot_Dev", "time": "2m ago", "text": "Welcome to the QuantBot Pro community! Feel free to ask questions and share your strategies."},
        {"author": "TraderJoe", "time": "5m ago", "text": "Just deployed the momentum strategy on BTC/USDT. Let's see how it performs!"},
        {"author": "AlgoQueen", "time": "12m ago", "text": "Has anyone tried the new grid trading strategy? The backtest results look promising."},
    ],
    "strategies": [],
    "market-talk": [],
    "help": [],
    "show-and-tell": [],
}


@router.get("/community/messages")
async def get_channel_messages(
    request: Request,
    channel: str = Query("general", description="Channel name"),
    limit: int = Query(50, description="Max messages to return"),
):
    """Get messages for a specific community channel."""
    channel_messages = _messages.get(channel, [])
    return {
        "channel": channel,
        "messages": channel_messages[-limit:],
        "total": len(channel_messages),
    }


@router.post("/community/messages")
async def send_channel_message(request: Request):
    """Send a message to a community channel."""
    try:
        body = await request.json()
    except Exception:
        return {"error": "Invalid request body"}, 400

    text = body.get("text", "").strip()
    channel = body.get("channel", "general")
    author = body.get("author", "You")

    if not text:
        return {"error": "Message text is required"}, 400

    if channel not in _messages:
        _messages[channel] = []

    message = {
        "author": author,
        "time": "Just now",
        "text": text,
        "timestamp": int(time.time()),
    }
    _messages[channel].append(message)

    return {
        "status": "sent",
        "message": message,
        "channel": channel,
    }


@router.get("/community/signals")
async def get_shared_signals(
    request: Request,
    strategy: Optional[str] = Query(None, description="Filter by strategy"),
    symbol: Optional[str] = Query(None, description="Filter by symbol"),
    limit: int = Query(20, description="Max signals to return"),
):
    """Get shared trading signals from the community."""
    # Mock signals data
    all_signals = [
        {
            "id": 1,
            "author": "AlgoQueen",
            "initials": "AQ",
            "avatar_color": "#818cf8",
            "strategy": "Momentum",
            "direction": "LONG",
            "symbol": "BTC/USDT",
            "price": 67420.0,
            "target": 69800.0,
            "stop": 66100.0,
            "expected_return": 4.2,
            "confidence": 78,
            "upvotes": 24,
            "copies": 12,
            "time": "2h ago",
        },
        {
            "id": 2,
            "author": "TraderJoe",
            "initials": "TJ",
            "avatar_color": "#f59e0b",
            "strategy": "Grid Trading",
            "direction": "SHORT",
            "symbol": "ETH/USDT",
            "price": 3420.0,
            "target": 3350.0,
            "stop": 3500.0,
            "expected_return": 2.8,
            "confidence": 65,
            "upvotes": 18,
            "copies": 7,
            "time": "5h ago",
        },
        {
            "id": 3,
            "author": "QuantMaster",
            "initials": "QM",
            "avatar_color": "#10b981",
            "strategy": "Mean Reversion",
            "direction": "LONG",
            "symbol": "SOL/USDT",
            "price": 145.0,
            "target": 158.0,
            "stop": 139.0,
            "expected_return": 3.5,
            "confidence": 72,
            "upvotes": 12,
            "copies": 5,
            "time": "8h ago",
        },
    ]

    # Apply filters
    filtered = all_signals
    if strategy and strategy != "all":
        filtered = [s for s in filtered if s["strategy"].lower().replace(" ", "_") == strategy.lower()]
    if symbol and symbol != "all":
        filtered = [s for s in filtered if s["symbol"] == symbol]

    return {
        "signals": filtered[:limit],
        "total": len(filtered),
    }
