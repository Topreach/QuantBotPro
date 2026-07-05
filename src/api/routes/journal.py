"""
Trade Journal Routes
====================
REST API endpoints for the Trade Journal.
Provides trade recording, retrieval, and performance analysis.
"""

import logging
import os
import uuid
from typing import Optional

from fastapi import APIRouter, HTTPException, Path, Query, Request, UploadFile, File, Form
from fastapi.responses import JSONResponse

from api.models.journal import (
    JournalStatusResponse,
    JournalSummaryResponse,
    TradeEntryRequest,
    TradeEntryResponse,
    TradeExitRequest,
)
from api.services.journal_service import (
    get_closed_trades,
    get_journal_status,
    get_journal_summary,
    get_open_trades,
    record_entry,
    record_exit,
)

logger = logging.getLogger(__name__)
router = APIRouter()

# Screenshot upload directory
SCREENSHOT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "screenshots")
os.makedirs(SCREENSHOT_DIR, exist_ok=True)


@router.post("/entry", response_model=TradeEntryResponse)
async def journal_entry(
    request: Request,
    body: TradeEntryRequest,
):
    """
    Record a trade entry in the journal.

    Creates a new trade entry with full context including
    entry reason, strategy, and market regime.
    """
    entry = record_entry(
        symbol=body.symbol,
        side=body.side,
        price=body.price,
        quantity=body.quantity,
        reason=body.reason,
        strategy=body.strategy,
        regime=body.regime,
        tags=body.tags,
    )
    return TradeEntryResponse(**entry.to_dict())


@router.post("/exit", response_model=TradeEntryResponse)
async def journal_exit(
    request: Request,
    body: TradeExitRequest,
):
    """
    Record a trade exit.

    Finds the most recent open trade for the symbol and closes it
    with the given price and reason. Auto-calculates PnL and
    generates trade rating, mistakes, and lessons.
    """
    entry = record_exit(
        symbol=body.symbol,
        price=body.price,
        reason=body.reason,
    )
    if entry is None:
        raise HTTPException(
            status_code=404,
            detail=f"No open trade found for {body.symbol}",
        )
    return TradeEntryResponse(**entry.to_dict())


@router.get("/open", response_model=list[TradeEntryResponse])
async def journal_open_trades(request: Request):
    """Get all currently open trades."""
    trades = get_open_trades()
    return [TradeEntryResponse(**t) for t in trades]


@router.get("/closed", response_model=list[TradeEntryResponse])
async def journal_closed_trades(
    request: Request,
    symbol: Optional[str] = Query(None, description="Filter by symbol"),
    limit: int = Query(50, ge=1, le=500, description="Max items"),
):
    """Get closed trades, optionally filtered by symbol."""
    trades = get_closed_trades(symbol=symbol, limit=limit)
    return [TradeEntryResponse(**t) for t in trades]


@router.get("/summary", response_model=JournalSummaryResponse)
async def journal_summary(request: Request):
    """
    Get summary statistics from the trade journal.

    Returns win rate, PnL, profit factor, best/worst trades,
    recent mistakes, and strategy-level performance breakdown.
    """
    summary = get_journal_summary()
    return JournalSummaryResponse(**summary)


@router.get("/status", response_model=JournalStatusResponse)
async def journal_status(request: Request):
    """Get the status of the Trade Journal."""
    status = get_journal_status()
    return JournalStatusResponse(**status)


@router.post("/screenshot")
async def journal_screenshot(
    request: Request,
    file: UploadFile = File(...),
    trade_id: str = Form(...),
    notes: Optional[str] = Form(None),
):
    """
    Upload a screenshot for a trade journal entry.

    Accepts image files (PNG, JPG, JPEG, GIF) and saves them to
    the data/screenshots directory. Returns the file path and URL.
    """
    # Validate file type
    allowed_types = {"image/png", "image/jpeg", "image/gif", "image/jpg"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type '{file.content_type}'. Allowed: PNG, JPG, JPEG, GIF",
        )

    # Validate file size (max 5MB)
    max_size = 5 * 1024 * 1024
    contents = await file.read()
    if len(contents) > max_size:
        raise HTTPException(
            status_code=400,
            detail="File too large. Maximum size is 5MB",
        )

    try:
        # Generate unique filename
        ext = os.path.splitext(file.filename or "screenshot.png")[1] or ".png"
        filename = f"{trade_id}_{uuid.uuid4().hex[:8]}{ext}"
        filepath = os.path.join(SCREENSHOT_DIR, filename)

        # Save file
        with open(filepath, "wb") as f:
            f.write(contents)

        # Return result
        return JSONResponse(
            content={
                "success": True,
                "filename": filename,
                "path": f"/data/screenshots/{filename}",
                "trade_id": trade_id,
                "notes": notes,
                "size_bytes": len(contents),
            }
        )
    except Exception as e:
        logger.error("Screenshot upload failed: %s", str(e), exc_info=True)
        raise HTTPException(
            status_code=500, detail=f"Screenshot upload failed: {str(e)}"
        )
