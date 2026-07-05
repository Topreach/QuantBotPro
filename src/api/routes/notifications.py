"""
Notification Routes
====================
REST API endpoints for Notification Center.
Provides listing notifications and marking them as read.
"""

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query, Request

logger = logging.getLogger(__name__)
router = APIRouter()

# In-memory notification store
_notifications_store: List[Dict[str, Any]] = []
_notification_id_counter: int = 0


def _get_notifications_for_user(user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
    """Get notifications for a specific user, most recent first."""
    user_notifs = [n for n in _notifications_store if n.get("user_id") == user_id or n.get("user_id") == "all"]
    user_notifs.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    return user_notifs[:limit]


def _seed_default_notifications() -> None:
    """Seed some default notifications for demo purposes."""
    global _notification_id_counter
    if _notifications_store:
        return

    now = datetime.now(timezone.utc)
    defaults = [
        {
            "id": "notif_1",
            "user_id": "all",
            "icon": "fa-robot",
            "color": "var(--accent)",
            "message": "AI Prediction Engine completed analysis for BTC/USDT — confidence 78.3%",
            "is_read": False,
            "created_at": now.isoformat(),
        },
        {
            "id": "notif_2",
            "user_id": "all",
            "icon": "fa-chart-line",
            "color": "var(--success)",
            "message": "Portfolio rebalancing completed successfully. New allocation applied.",
            "is_read": False,
            "created_at": now.isoformat(),
        },
        {
            "id": "notif_3",
            "user_id": "all",
            "icon": "fa-exclamation-triangle",
            "color": "var(--warning)",
            "message": "Risk limit warning: Drawdown approaching 5% threshold on ETH/USDT position.",
            "is_read": False,
            "created_at": now.isoformat(),
        },
        {
            "id": "notif_4",
            "user_id": "all",
            "icon": "fa-bolt",
            "color": "var(--danger)",
            "message": "Kill switch triggered: Automated stop-loss executed on 3 positions.",
            "is_read": True,
            "created_at": now.isoformat(),
        },
        {
            "id": "notif_5",
            "user_id": "all",
            "icon": "fa-newspaper",
            "color": "var(--text-muted)",
            "message": "Market News: Fed holds interest rates steady at 5.25% — market reacts positively.",
            "is_read": True,
            "created_at": now.isoformat(),
        },
    ]
    _notifications_store.extend(defaults)
    _notification_id_counter = len(defaults)


_seed_default_notifications()


@router.get("/notifications")
async def list_notifications(
    request: Request,
    user_id: Optional[str] = Query(None, description="User ID"),
    limit: int = Query(50, ge=1, le=200),
):
    """Get notifications for the current user."""
    uid = user_id or "anonymous"
    notifs = _get_notifications_for_user(uid, limit)
    return notifs


@router.post("/notifications/read-all")
async def mark_all_notifications_read(
    request: Request,
    user_id: Optional[str] = Query(None, description="User ID"),
):
    """Mark all notifications as read for the current user."""
    uid = user_id or "anonymous"
    count = 0
    for n in _notifications_store:
        if n.get("user_id") == uid or n.get("user_id") == "all":
            if not n.get("is_read"):
                n["is_read"] = True
                count += 1
    return {"message": f"Marked {count} notification(s) as read", "count": count}


@router.post("/notifications")
async def create_notification(request: Request):
    """Create a new notification (for internal use)."""
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid request body")

    global _notification_id_counter
    _notification_id_counter += 1

    notification = {
        "id": f"notif_{_notification_id_counter}",
        "user_id": body.get("user_id", "all"),
        "icon": body.get("icon", "fa-bell"),
        "color": body.get("color", "var(--text-muted)"),
        "message": body.get("message", ""),
        "is_read": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    _notifications_store.append(notification)
    return notification
