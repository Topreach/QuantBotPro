"""
Marketplace Routes
==================
REST API endpoints for the Strategy Marketplace — browse, publish, purchase,
and deploy community trading strategies.

Phase 3: Commercial Platform
"""

import logging
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Request

from api.services.revenue_service import record_sale

logger = logging.getLogger(__name__)
router = APIRouter()

# In-memory marketplace store (replace with DB in production)
_marketplace_strategies: List[Dict[str, Any]] = [
    {
        "id": "mp-001",
        "name": "Mean Reversion Pro",
        "description": "Advanced mean reversion strategy with volatility filtering and adaptive entry/exit logic",
        "author": "QuantLab",
        "price": 49.0,
        "rating": 4.8,
        "users": 1200,
        "win_rate": 0.72,
        "roi_30d": 8.3,
        "max_drawdown": 12.5,
        "sharpe": 1.8,
        "category": "mean_reversion",
        "tags": ["volatility", "adaptive", "mean-reversion"],
        "difficulty": "intermediate",
        "is_published": True,
        "created_at": "2026-01-15T00:00:00Z",
        "updated_at": "2026-06-20T00:00:00Z",
    },
    {
        "id": "mp-002",
        "name": "Momentum X",
        "description": "Multi-timeframe momentum strategy with AI-powered exit signals and trend confirmation",
        "author": "AlphaSeek",
        "price": 79.0,
        "rating": 4.6,
        "users": 890,
        "win_rate": 0.68,
        "roi_30d": 12.1,
        "max_drawdown": 18.2,
        "sharpe": 1.5,
        "category": "momentum",
        "tags": ["momentum", "multi-tf", "ai-exit"],
        "difficulty": "advanced",
        "is_published": True,
        "created_at": "2026-02-01T00:00:00Z",
        "updated_at": "2026-06-18T00:00:00Z",
    },
    {
        "id": "mp-003",
        "name": "Arbitrage Scanner",
        "description": "Cross-exchange arbitrage with real-time execution engine and latency monitoring",
        "author": "ArbitrageAI",
        "price": 99.0,
        "rating": 4.9,
        "users": 650,
        "win_rate": 0.81,
        "roi_30d": 5.7,
        "max_drawdown": 4.2,
        "sharpe": 2.4,
        "category": "arbitrage",
        "tags": ["arbitrage", "cross-exchange", "low-latency"],
        "difficulty": "expert",
        "is_published": True,
        "created_at": "2026-03-10T00:00:00Z",
        "updated_at": "2026-06-22T00:00:00Z",
    },
    {
        "id": "mp-004",
        "name": "Grid Bot Elite",
        "description": "Intelligent grid trading with dynamic range adjustment and volatility scaling",
        "author": "GridMaster",
        "price": 39.0,
        "rating": 4.5,
        "users": 2100,
        "win_rate": 0.65,
        "roi_30d": 6.8,
        "max_drawdown": 8.1,
        "sharpe": 1.9,
        "category": "grid",
        "tags": ["grid", "range-trading", "volatility-scaling"],
        "difficulty": "beginner",
        "is_published": True,
        "created_at": "2026-01-05T00:00:00Z",
        "updated_at": "2026-06-15T00:00:00Z",
    },
    {
        "id": "mp-005",
        "name": "Statistical Arbitrage Pair",
        "description": "Pairs trading strategy using cointegration and z-score entry signals",
        "author": "StatArb Ltd",
        "price": 149.0,
        "rating": 4.7,
        "users": 340,
        "win_rate": 0.76,
        "roi_30d": 9.5,
        "max_drawdown": 6.8,
        "sharpe": 2.1,
        "category": "stat_arb",
        "tags": ["pairs", "cointegration", "z-score"],
        "difficulty": "advanced",
        "is_published": True,
        "created_at": "2026-04-20T00:00:00Z",
        "updated_at": "2026-06-21T00:00:00Z",
    },
    {
        "id": "mp-006",
        "name": "Options Gamma Scalper",
        "description": "Automated gamma scalping for options with delta hedging and volatility forecasting",
        "author": "OptionsAI",
        "price": 199.0,
        "rating": 4.4,
        "users": 180,
        "win_rate": 0.62,
        "roi_30d": 15.3,
        "max_drawdown": 22.0,
        "sharpe": 1.2,
        "category": "options",
        "tags": ["options", "gamma", "delta-hedging"],
        "difficulty": "expert",
        "is_published": True,
        "created_at": "2026-05-01T00:00:00Z",
        "updated_at": "2026-06-19T00:00:00Z",
    },
]

# User's purchased/deployed strategies
_user_strategies: Dict[str, List[Dict[str, Any]]] = {}


@router.get("/marketplace/strategies")
async def list_marketplace_strategies(
    request: Request,
    category: Optional[str] = None,
    difficulty: Optional[str] = None,
    min_rating: Optional[float] = None,
    sort_by: Optional[str] = "rating",
):
    """List all published marketplace strategies with optional filters."""
    strategies = [s for s in _marketplace_strategies if s.get("is_published", False)]

    if category:
        strategies = [s for s in strategies if s.get("category") == category]
    if difficulty:
        strategies = [s for s in strategies if s.get("difficulty") == difficulty]
    if min_rating:
        strategies = [s for s in strategies if (s.get("rating") or 0) >= min_rating]

    if sort_by == "rating":
        strategies.sort(key=lambda s: s.get("rating", 0), reverse=True)
    elif sort_by == "price":
        strategies.sort(key=lambda s: s.get("price", 0))
    elif sort_by == "users":
        strategies.sort(key=lambda s: s.get("users", 0), reverse=True)
    elif sort_by == "roi":
        strategies.sort(key=lambda s: s.get("roi_30d", 0), reverse=True)

    return {"strategies": strategies, "total": len(strategies)}


@router.get("/marketplace/strategies/{strategy_id}")
async def get_marketplace_strategy(request: Request, strategy_id: str):
    """Get detailed information about a specific marketplace strategy."""
    for s in _marketplace_strategies:
        if s["id"] == strategy_id:
            return {"strategy": s}
    return {"error": "Strategy not found"}, 404


@router.post("/marketplace/strategies")
async def publish_strategy(request: Request):
    """Publish a new strategy to the marketplace."""
    try:
        body = await request.json()
    except Exception:
        return {"error": "Invalid request body"}, 400

    strategy = {
        "id": f"mp-{datetime.utcnow().strftime('%Y%m%d%H%M%S')}",
        "name": body.get("name", "Unnamed Strategy"),
        "description": body.get("description", ""),
        "author": body.get("author", "Anonymous"),
        "price": float(body.get("price", 0)),
        "rating": 0.0,
        "users": 0,
        "win_rate": float(body.get("win_rate", 0)),
        "roi_30d": float(body.get("roi_30d", 0)),
        "max_drawdown": float(body.get("max_drawdown", 0)),
        "sharpe": float(body.get("sharpe", 0)),
        "category": body.get("category", "other"),
        "tags": body.get("tags", []),
        "difficulty": body.get("difficulty", "intermediate"),
        "is_published": body.get("is_published", False),
        "created_at": datetime.utcnow().isoformat() + "Z",
        "updated_at": datetime.utcnow().isoformat() + "Z",
    }

    _marketplace_strategies.append(strategy)
    logger.info(f"New marketplace strategy published: {strategy['id']} - {strategy['name']}")
    return {"strategy": strategy, "message": "Strategy published successfully"}


@router.post("/marketplace/purchase")
async def purchase_strategy(request: Request):
    """Purchase a marketplace strategy for the authenticated user."""
    try:
        body = await request.json()
    except Exception:
        return {"error": "Invalid request body"}, 400

    strategy_id = body.get("strategy_id")
    user_id = body.get("user_id", "anonymous")
    referrer_id = body.get("referrer_id")

    if not strategy_id:
        return {"error": "strategy_id is required"}, 400

    strategy = None
    for s in _marketplace_strategies:
        if s["id"] == strategy_id:
            strategy = s
            break

    if not strategy:
        return {"error": "Strategy not found"}, 404

    if user_id not in _user_strategies:
        _user_strategies[user_id] = []

    # Check if already purchased
    for us in _user_strategies[user_id]:
        if us.get("strategy_id") == strategy_id:
            return {"error": "Strategy already purchased"}, 409

    purchase = {
        "strategy_id": strategy_id,
        "name": strategy["name"],
        "category": strategy.get("category", "other"),
        "rating": strategy.get("rating", 0),
        "win_rate": strategy.get("win_rate", 0),
        "price": strategy["price"],
        "is_deployed": False,
    }
    _user_strategies[user_id].append(purchase)

    # Increment user count
    strategy["users"] = (strategy.get("users") or 0) + 1

    # Record revenue sharing for this sale
    author_id = strategy.get("author_id", "unknown")
    purchase_price = float(strategy.get("price", 0))
    try:
        record_sale(
            record_id=str(uuid.uuid4()),
            strategy_id=strategy_id,
            strategy_name=strategy["name"],
            author_id=author_id,
            buyer_id=user_id,
            purchase_price=purchase_price,
            referrer_id=referrer_id,
        )
        logger.info(f"Revenue recorded for strategy {strategy_id} sale to {user_id}")
    except Exception as e:
        logger.warning(f"Failed to record revenue for strategy {strategy_id}: {e}")

    logger.info(f"User {user_id} purchased strategy {strategy_id}")
    return {"purchase": purchase, "message": "Strategy purchased successfully"}


@router.get("/marketplace/my-strategies")
async def get_my_strategies(request: Request, user_id: Optional[str] = "anonymous"):
    """Get all strategies purchased by the authenticated user."""
    strategies = _user_strategies.get(user_id, [])
    return {"strategies": strategies, "total": len(strategies)}


@router.post("/marketplace/deploy")
async def deploy_strategy(request: Request):
    """Deploy a purchased strategy to live trading."""
    try:
        body = await request.json()
    except Exception:
        return {"error": "Invalid request body"}, 400

    strategy_id = body.get("strategy_id")
    user_id = body.get("user_id", "anonymous")

    if not strategy_id:
        return {"error": "strategy_id is required"}, 400

    user_strats = _user_strategies.get(user_id, [])
    for us in user_strats:
        if us.get("strategy_id") == strategy_id:
            us["is_deployed"] = True
            us["deployed_at"] = datetime.utcnow().isoformat() + "Z"
            logger.info(f"User {user_id} deployed strategy {strategy_id}")
            return {"strategy": us, "message": "Strategy deployed successfully"}

    return {"error": "Strategy not found in your purchases"}, 404


@router.post("/marketplace/undeploy")
async def undeploy_strategy(request: Request):
    """Undeploy a previously deployed strategy."""
    try:
        body = await request.json()
    except Exception:
        return {"error": "Invalid request body"}, 400

    strategy_id = body.get("strategy_id")
    user_id = body.get("user_id", "anonymous")

    user_strats = _user_strategies.get(user_id, [])
    for us in user_strats:
        if us.get("strategy_id") == strategy_id:
            us["is_deployed"] = False
            us["undeployed_at"] = datetime.utcnow().isoformat() + "Z"
            return {"strategy": us, "message": "Strategy undeployed successfully"}

    return {"error": "Strategy not found"}, 404


@router.get("/marketplace/categories")
async def get_marketplace_categories(request: Request):
    """Get available strategy categories with counts."""
    categories = {}
    for s in _marketplace_strategies:
        cat = s.get("category", "other")
        if cat not in categories:
            categories[cat] = {"count": 0, "name": cat.replace("_", " ").title()}
        categories[cat]["count"] += 1
    return {"categories": categories}
