"""
Copy Trading Routes
===================
REST API endpoints for copy trading — browse signal providers, manage
copy relations, and view copied trades.

Phase 3: Commercial Platform
"""

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Request

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_copy_trading(request: Request) -> Any:
    """Extract CopyTradingEngine from app state."""
    return getattr(request.app.state, "copy_trading_engine", None)


@router.get("/copy-trading/providers")
async def list_providers(
    request: Request,
    sort_by: Optional[str] = "followers",
):
    """List all available signal providers for copy trading."""
    engine = _get_copy_trading(request)
    if engine is None:
        return {"providers": [], "total": 0}

    providers = engine.get_providers(sort_by=sort_by)
    return {
        "providers": [
            {
                "id": p.id,
                "name": p.name,
                "total_followers": p.total_followers,
                "total_pnl": p.total_pnl,
                "win_rate": p.win_rate,
                "total_trades": p.total_trades,
                "sharpe_ratio": p.sharpe_ratio,
                "max_drawdown": p.max_drawdown,
                "roi_30d": p.roi_30d,
                "roi_90d": p.roi_90d,
                "avg_trade_duration_hours": p.avg_trade_duration_hours,
                "preferred_markets": p.preferred_markets,
                "is_active": p.is_active,
                "risk_score": p.risk_score,
            }
            for p in providers
        ],
        "total": len(providers),
    }


@router.get("/copy-trading/providers/{provider_id}")
async def get_provider(request: Request, provider_id: str):
    """Get detailed information about a specific signal provider."""
    engine = _get_copy_trading(request)
    if engine is None:
        return {"error": "Copy trading engine not initialized"}, 503

    provider = engine.get_provider(provider_id)
    if not provider:
        return {"error": "Provider not found"}, 404

    return {
        "provider": {
            "id": provider.id,
            "name": provider.name,
            "total_followers": provider.total_followers,
            "total_pnl": provider.total_pnl,
            "win_rate": provider.win_rate,
            "total_trades": provider.total_trades,
            "sharpe_ratio": provider.sharpe_ratio,
            "max_drawdown": provider.max_drawdown,
            "roi_30d": provider.roi_30d,
            "roi_90d": provider.roi_90d,
            "avg_trade_duration_hours": provider.avg_trade_duration_hours,
            "preferred_markets": provider.preferred_markets,
            "is_active": provider.is_active,
            "risk_score": provider.risk_score,
        }
    }


@router.post("/copy-trading/start")
async def start_copying(request: Request):
    """Start copying a signal provider."""
    try:
        body = await request.json()
    except Exception:
        return {"error": "Invalid request body"}, 400

    engine = _get_copy_trading(request)
    if engine is None:
        return {"error": "Copy trading engine not initialized"}, 503

    follower_id = body.get("follower_id", "anonymous")
    provider_id = body.get("provider_id")
    copy_mode = body.get("copy_mode", "proportional")
    risk_level = body.get("risk_level", "moderate")
    max_allocation = float(body.get("max_allocation", 1000.0))

    if not provider_id:
        return {"error": "provider_id is required"}, 400

    relation = engine.start_copying(
        follower_id=follower_id,
        provider_id=provider_id,
        copy_mode=copy_mode,
        risk_level=risk_level,
        max_allocation=max_allocation,
    )

    if not relation:
        return {"error": "Failed to start copy trading. Already copying this provider?"}, 409

    return {
        "relation": {
            "id": relation.id,
            "follower_id": relation.follower_id,
            "provider_id": relation.provider_id,
            "copy_mode": relation.copy_mode.value,
            "risk_level": relation.risk_level.value,
            "max_allocation": relation.max_allocation,
            "is_active": relation.is_active,
            "created_at": relation.created_at,
        },
        "message": "Now copying this provider",
    }


@router.post("/copy-trading/stop")
async def stop_copying(request: Request):
    """Stop copying a signal provider."""
    try:
        body = await request.json()
    except Exception:
        return {"error": "Invalid request body"}, 400

    engine = _get_copy_trading(request)
    if engine is None:
        return {"error": "Copy trading engine not initialized"}, 503

    relation_id = body.get("relation_id")
    if not relation_id:
        return {"error": "relation_id is required"}, 400

    success = engine.stop_copying(relation_id)
    if not success:
        return {"error": "Copy relation not found"}, 404

    return {"message": "Copy trading stopped"}


@router.get("/copy-trading/my-relations")
async def get_my_relations(request: Request, follower_id: Optional[str] = "anonymous"):
    """Get all copy trading relations for the authenticated user."""
    engine = _get_copy_trading(request)
    if engine is None:
        return {"relations": [], "total": 0}

    relations = engine.get_follower_relations(follower_id)
    return {
        "relations": [
            {
                "id": r.id,
                "provider_id": r.provider_id,
                "copy_mode": r.copy_mode.value,
                "risk_level": r.risk_level.value,
                "max_allocation": r.max_allocation,
                "is_active": r.is_active,
                "total_copied_pnl": r.total_copied_pnl,
                "total_copied_trades": r.total_copied_trades,
                "created_at": r.created_at,
            }
            for r in relations
        ],
        "total": len(relations),
    }


@router.get("/copy-trading/my-trades")
async def get_my_copy_trades(
    request: Request,
    follower_id: Optional[str] = "anonymous",
    status: Optional[str] = None,
    limit: Optional[int] = 50,
):
    """Get all copy trades for the authenticated user."""
    engine = _get_copy_trading(request)
    if engine is None:
        return {"trades": [], "total": 0}

    trades = engine.get_follower_trades(follower_id, status=status, limit=limit)
    return {
        "trades": [
            {
                "id": t.id,
                "provider_id": t.provider_id,
                "symbol": t.symbol,
                "side": t.side,
                "copied_quantity": t.copied_quantity,
                "entry_price": t.entry_price,
                "current_price": t.current_price,
                "exit_price": t.exit_price,
                "pnl": t.pnl,
                "pnl_percent": t.pnl_percent,
                "status": t.status,
                "opened_at": t.opened_at,
                "closed_at": t.closed_at,
            }
            for t in trades
        ],
        "total": len(trades),
    }


@router.get("/copy-trading/status")
async def get_copy_trading_status(request: Request):
    """Get copy trading engine status."""
    engine = _get_copy_trading(request)
    if engine is None:
        return {"status": "not_initialized"}

    status = engine.get_status()
    return {"status": "active", **status}
