"""
Orders Routes
=============
REST API endpoints for order management.
Provides order placement, listing, and cancellation.
"""

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request

from api.middleware import UnauthorizedException, get_current_user

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_order_manager(request: Request) -> Any:
    """Extract order manager from app state."""
    return getattr(request.app.state, "order_manager", None)


@router.get("/open")
async def list_open_orders(request: Request, user: Dict[str, Any] = Depends(get_current_user)):
    """
    Get all currently open orders.

    Requires authentication.
    """
    om = _get_order_manager(request)
    if om is None:
        return {"orders": []}
    try:
        orders = om.get_open_orders()
        return {"orders": orders or []}
    except Exception as e:
        logger.warning("Failed to fetch open orders: %s", e)
        return {"orders": []}


@router.get("/history")
async def list_order_history(
    request: Request,
    limit: int = 100,
    user: Dict[str, Any] = Depends(get_current_user),
):
    """
    Get order history.

    Requires authentication.
    """
    om = _get_order_manager(request)
    if om is None:
        return {"orders": []}
    try:
        history = om.get_order_history(limit=limit)
        return {"orders": history or []}
    except Exception as e:
        logger.warning("Failed to fetch order history: %s", e)
        return {"orders": []}


@router.post("/place")
async def place_order(request: Request, user: Dict[str, Any] = Depends(get_current_user)):
    """
    Place a new order.

    Requires authentication.
    """
    body = await request.json()
    symbol = body.get("symbol")
    side = body.get("side")
    order_type = body.get("type", "market")
    quantity = body.get("quantity")
    price = body.get("price")
    stop_price = body.get("stop_price")

    if not all([symbol, side, quantity]):
        raise HTTPException(status_code=400, detail="Missing required fields: symbol, side, quantity")

    om = _get_order_manager(request)
    if om is None:
        raise HTTPException(status_code=503, detail="Order manager not available")

    try:
        order = om.place_order(
            symbol=symbol,
            side=side,
            order_type=order_type,
            quantity=quantity,
            price=price,
            stop_price=stop_price,
        )
        return {"order": order, "status": "placed"}
    except Exception as e:
        logger.error("Failed to place order: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/{order_id}/cancel")
async def cancel_order(order_id: str, request: Request, user: Dict[str, Any] = Depends(get_current_user)):
    """
    Cancel an existing order.

    Requires authentication.
    """
    om = _get_order_manager(request)
    if om is None:
        raise HTTPException(status_code=503, detail="Order manager not available")

    try:
        result = om.cancel_order(order_id)
        return {"status": "cancelled", "order_id": order_id}
    except Exception as e:
        logger.error("Failed to cancel order %s: %s", order_id, e)
        raise HTTPException(status_code=500, detail=str(e))
