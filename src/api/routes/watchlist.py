"""
Watchlist Routes
================
Endpoints for managing user watchlists.
"""

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_current_user_id(request: Request) -> str:
    """Extract the authenticated user's ID from the request."""
    user_id = getattr(request.state, "user_id", None)
    if not user_id:
        # Fallback: try to get from auth middleware
        user = getattr(request.state, "user", None)
        if user:
            user_id = user.get("id") or user.get("sub")
    if not user_id:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return user_id


@router.get("")
async def list_watchlists(request: Request):
    """List all watchlists for the authenticated user."""
    user_id = _get_current_user_id(request)
    # Load from user data
    from api.services.auth_service import get_user_by_id
    user = get_user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    watchlists = user.get("watchlists", [])
    return watchlists


@router.post("")
async def create_watchlist(request: Request):
    """Create a new watchlist."""
    body = await request.json()
    name = body.get("name", "").strip()
    symbols = body.get("symbols", [])
    if not name:
        raise HTTPException(status_code=400, detail="Watchlist name is required")

    user_id = _get_current_user_id(request)
    from api.services.auth_service import get_user_by_id, save_user
    user = get_user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    watchlists = user.get("watchlists", [])
    new_watchlist = {
        "id": f"wl_{int(datetime.now(timezone.utc).timestamp())}",
        "name": name,
        "symbols": symbols if isinstance(symbols, list) else [],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    watchlists.append(new_watchlist)
    user["watchlists"] = watchlists
    save_user(user_id, user)
    return new_watchlist


@router.delete("/{watchlist_id}")
async def delete_watchlist(request: Request, watchlist_id: str):
    """Delete a watchlist by ID."""
    user_id = _get_current_user_id(request)
    from api.services.auth_service import get_user_by_id, save_user
    user = get_user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    watchlists = user.get("watchlists", [])
    updated = [w for w in watchlists if w.get("id") != watchlist_id]
    if len(updated) == len(watchlists):
        raise HTTPException(status_code=404, detail="Watchlist not found")

    user["watchlists"] = updated
    save_user(user_id, user)
    return {"status": "deleted", "id": watchlist_id}
