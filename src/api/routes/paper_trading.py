"""
Paper Trading Routes
====================
REST API endpoints for managing paper trading accounts.
Each user gets $1,000 USDT of virtual paper money to test the system
in live market conditions before committing real capital.

Endpoints:
- GET  /api/v1/paper-trading/account       — Get user's paper account & performance
- POST /api/v1/paper-trading/account/reset — Reset paper account to $1,000
- GET  /api/v1/paper-trading/positions     — Get open positions
- GET  /api/v1/paper-trading/trades        — Get trade history
- GET  /api/v1/paper-trading/equity-curve  — Get equity curve for charting
- GET  /api/v1/paper-trading/admin/summary — Admin: all accounts overview
- GET  /api/v1/paper-trading/admin/stats   — Admin: aggregate statistics
"""

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_paper_manager(request: Request) -> Any:
    """Extract PaperTradingManager from app state."""
    manager = getattr(request.app.state, "paper_trading_manager", None)
    if manager is None:
        raise HTTPException(status_code=503, detail="Paper trading manager not initialized")
    return manager


def _get_current_user(request: Request) -> str:
    """Extract current user ID from request (JWT or demo fallback)."""
    # Try to get user from JWT auth
    user_id = getattr(request.state, "user_id", None)
    if user_id:
        return user_id

    # Fallback: check Authorization header
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        token = auth_header[7:]
        jwt_auth = getattr(request.app.state, "jwt_auth", None)
        if jwt_auth:
            payload = jwt_auth.verify_token(token)
            if payload and "sub" in payload:
                return payload["sub"]

    # Demo fallback
    return "demo_user"


# ── User Endpoints ──────────────────────────────────────────────


@router.get("/account")
async def get_paper_account(request: Request):
    """
    Get the current user's paper trading account with performance metrics.
    Auto-creates the account if it doesn't exist yet.
    """
    manager = _get_paper_manager(request)
    user_id = _get_current_user(request)
    account = manager.get_or_create_account(user_id)
    return {
        "user_id": user_id,
        "account": account.to_dict(),
    }


@router.post("/account/reset")
async def reset_paper_account(request: Request):
    """
    Reset the user's paper trading account to initial $1,000 capital.
    All positions are closed and trade history is cleared.
    """
    manager = _get_paper_manager(request)
    user_id = _get_current_user(request)
    success = manager.reset_account(user_id)
    if not success:
        # Auto-create if doesn't exist
        manager.get_or_create_account(user_id)
    account = manager.get_or_create_account(user_id)
    return {
        "message": f"Paper account reset to ${account.initial_capital:,.2f}",
        "account": account.to_dict(),
    }


@router.get("/positions")
async def get_paper_positions(request: Request):
    """Get all open positions in the user's paper account."""
    manager = _get_paper_manager(request)
    user_id = _get_current_user(request)
    account = manager.get_or_create_account(user_id)
    return {
        "user_id": user_id,
        "positions": account.get_positions(),
        "total_open_positions": account.open_position_count,
    }


@router.get("/trades")
async def get_paper_trade_history(
    request: Request,
    limit: int = Query(50, description="Maximum number of trades to return"),
    offset: int = Query(0, description="Offset for pagination"),
):
    """Get the user's paper trade history with pagination."""
    manager = _get_paper_manager(request)
    user_id = _get_current_user(request)
    account = manager.get_or_create_account(user_id)
    trades = account.get_trade_history(limit=limit, offset=offset)
    return {
        "user_id": user_id,
        "trades": trades,
        "total_trades": account.total_trades,
        "limit": limit,
        "offset": offset,
    }


@router.get("/equity-curve")
async def get_paper_equity_curve(
    request: Request,
    limit: int = Query(1000, description="Maximum number of data points"),
):
    """Get the equity curve data for charting."""
    manager = _get_paper_manager(request)
    user_id = _get_current_user(request)
    account = manager.get_or_create_account(user_id)
    curve = account.get_equity_curve(limit=limit)
    return {
        "user_id": user_id,
        "equity_curve": curve,
        "points": len(curve),
    }


@router.get("/performance")
async def get_paper_performance(request: Request):
    """Get detailed performance metrics for the user's paper account."""
    manager = _get_paper_manager(request)
    user_id = _get_current_user(request)
    account = manager.get_or_create_account(user_id)
    return {
        "user_id": user_id,
        "performance": account.get_performance(),
    }


# ── Admin Endpoints ─────────────────────────────────────────────


@router.get("/admin/summary")
async def admin_paper_summary(request: Request):
    """Admin: Get summary of all paper trading accounts."""
    manager = _get_paper_manager(request)
    accounts = manager.get_all_accounts_summary()
    stats = manager.get_stats()
    return {
        "accounts": accounts,
        "stats": stats,
    }


@router.get("/admin/stats")
async def admin_paper_stats(request: Request):
    """Admin: Get aggregate statistics across all paper accounts."""
    manager = _get_paper_manager(request)
    return manager.get_stats()
