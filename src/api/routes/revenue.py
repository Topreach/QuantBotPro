"""
Revenue Sharing Routes
======================
REST API endpoints for the Strategy Marketplace Revenue Sharing system.
Handles revenue tracking, payouts, referral management, and admin reporting.

Phase 3: Commercial Platform — Strategy Marketplace Revenue Sharing
"""

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Path, Query, Request

from api.models.revenue import (
    AuthorRevenueSummaryResponse,
    PayoutRecordResponse,
    PayoutRequest,
    PayoutProcessRequest,
    PlatformRevenueSummaryResponse,
    ReferralLinkResponse,
    ReferralStatsResponse,
    RevenueRecordResponse,
    RevenueSplitResponse,
    RevenueStatusResponse,
)
from api.services.revenue_service import (
    calculate_split,
    cancel_payout,
    create_referral_link,
    get_all_pending_payouts,
    get_author_payouts,
    get_author_revenue_records,
    get_author_summary,
    get_pending_balance,
    get_platform_summary,
    get_referral_code,
    get_referral_stats,
    get_revenue_engine,
    get_revenue_status,
    process_payout,
    record_sale,
    request_payout,
    use_referral,
)

logger = logging.getLogger(__name__)
router = APIRouter()


# =============================================================================
# Revenue Split & Recording
# =============================================================================


@router.get("/revenue/split", response_model=RevenueSplitResponse)
async def get_revenue_split(
    request: Request,
    purchase_price: float = Query(..., gt=0, description="Purchase price"),
    referrer_id: Optional[str] = Query(None, description="Referrer user ID"),
):
    """Calculate the revenue split for a given purchase price."""
    split = calculate_split(purchase_price, referrer_id)
    return RevenueSplitResponse(**split)


@router.post("/revenue/record", response_model=RevenueRecordResponse)
async def record_strategy_sale(request: Request):
    """Record a strategy sale and calculate revenue distribution."""
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid request body")

    record_id = body.get("record_id")
    strategy_id = body.get("strategy_id")
    strategy_name = body.get("strategy_name")
    author_id = body.get("author_id")
    buyer_id = body.get("buyer_id")
    purchase_price = body.get("purchase_price")
    referrer_id = body.get("referrer_id")

    if not all([record_id, strategy_id, strategy_name, author_id, buyer_id, purchase_price]):
        raise HTTPException(
            status_code=400,
            detail="Missing required fields: record_id, strategy_id, strategy_name, author_id, buyer_id, purchase_price",
        )

    try:
        purchase_price = float(purchase_price)
    except (ValueError, TypeError):
        raise HTTPException(status_code=400, detail="purchase_price must be a number")

    record = record_sale(
        record_id=record_id,
        strategy_id=strategy_id,
        strategy_name=strategy_name,
        author_id=author_id,
        buyer_id=buyer_id,
        purchase_price=purchase_price,
        referrer_id=referrer_id,
    )

    if not record:
        raise HTTPException(status_code=500, detail="Failed to record sale")

    return RevenueRecordResponse(**record)


# =============================================================================
# Author Revenue
# =============================================================================


@router.get(
    "/revenue/authors/{author_id}/summary",
    response_model=AuthorRevenueSummaryResponse,
)
async def get_author_revenue_summary(
    request: Request,
    author_id: str = Path(..., description="Author user ID"),
):
    """Get comprehensive revenue summary for an author."""
    summary = get_author_summary(author_id)
    return AuthorRevenueSummaryResponse(**summary)


@router.get(
    "/revenue/authors/{author_id}/records",
    response_model=list[RevenueRecordResponse],
)
async def list_author_revenue_records(
    request: Request,
    author_id: str = Path(..., description="Author user ID"),
):
    """Get all revenue records for an author."""
    records = get_author_revenue_records(author_id)
    return [RevenueRecordResponse(**r) for r in records]


@router.get(
    "/revenue/authors/{author_id}/payouts",
    response_model=list[PayoutRecordResponse],
)
async def list_author_payouts(
    request: Request,
    author_id: str = Path(..., description="Author user ID"),
):
    """Get all payout records for an author."""
    payouts = get_author_payouts(author_id)
    return [PayoutRecordResponse(**p) for p in payouts]


@router.get(
    "/revenue/authors/{author_id}/balance",
)
async def get_author_pending_balance(
    request: Request,
    author_id: str = Path(..., description="Author user ID"),
):
    """Get pending revenue balance for an author."""
    balance = get_pending_balance(author_id)
    return {"author_id": author_id, "pending_balance": balance}


# =============================================================================
# Payout Management
# =============================================================================


@router.post("/revenue/payouts/request", response_model=PayoutRecordResponse)
async def request_author_payout(request: Request, body: PayoutRequest):
    """Request a payout for an author."""
    payout = request_payout(body.author_id)
    if not payout:
        raise HTTPException(
            status_code=400,
            detail=f"Insufficient balance for payout (min: $10.00)",
        )
    return PayoutRecordResponse(**payout)


@router.post("/revenue/payouts/process", response_model=PayoutRecordResponse)
async def process_author_payout(request: Request, body: PayoutProcessRequest):
    """Process a pending payout (admin only)."""
    success = process_payout(body.payout_id)
    if not success:
        raise HTTPException(
            status_code=400,
            detail="Failed to process payout. It may not exist or already processed.",
        )

    # Return the updated payout
    engine = get_revenue_engine()
    payout = engine._payout_records.get(body.payout_id)
    if payout:
        return PayoutRecordResponse(
            payout_id=payout.payout_id,
            author_id=payout.author_id,
            amount=payout.amount,
            status=payout.status.value,
            period_start=payout.period_start,
            period_end=payout.period_end,
            strategy_breakdown=payout.strategy_breakdown,
            created_at=payout.created_at,
            processed_at=payout.processed_at,
            notes=payout.notes,
        )
    return {"message": "Payout processed successfully"}


@router.post("/revenue/payouts/{payout_id}/cancel")
async def cancel_author_payout(
    request: Request,
    payout_id: str = Path(..., description="Payout ID to cancel"),
):
    """Cancel a pending payout."""
    success = cancel_payout(payout_id)
    if not success:
        raise HTTPException(
            status_code=400,
            detail="Failed to cancel payout. It may not exist or already processed.",
        )
    return {"message": f"Payout {payout_id} cancelled", "payout_id": payout_id}


@router.get("/revenue/payouts/pending", response_model=list[PayoutRecordResponse])
async def list_pending_payouts(request: Request):
    """Get all pending payouts (admin view)."""
    payouts = get_all_pending_payouts()
    return [PayoutRecordResponse(**p) for p in payouts]


# =============================================================================
# Referral System
# =============================================================================


@router.post("/revenue/referrals/create", response_model=ReferralLinkResponse)
async def create_referral(request: Request):
    """Create a referral link for a user."""
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid request body")

    referrer_id = body.get("referrer_id")
    if not referrer_id:
        raise HTTPException(status_code=400, detail="referrer_id is required")

    code = create_referral_link(referrer_id)
    return ReferralLinkResponse(referral_code=code, referrer_id=referrer_id)


@router.get(
    "/revenue/referrals/{referrer_id}/code",
)
async def get_referral_code_endpoint(
    request: Request,
    referrer_id: str = Path(..., description="Referrer user ID"),
):
    """Get the referral code for a user."""
    code = get_referral_code(referrer_id)
    if not code:
        raise HTTPException(
            status_code=404,
            detail="No referral code found for this user",
        )
    return {"referrer_id": referrer_id, "referral_code": code}


@router.post("/revenue/referrals/use")
async def use_referral_code(request: Request):
    """Use a referral code during purchase."""
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid request body")

    referral_code = body.get("referral_code")
    buyer_id = body.get("buyer_id")

    if not referral_code or not buyer_id:
        raise HTTPException(
            status_code=400,
            detail="referral_code and buyer_id are required",
        )

    referrer_id = use_referral(referral_code, buyer_id)
    if not referrer_id:
        raise HTTPException(
            status_code=400,
            detail="Invalid referral code",
        )

    return {
        "referrer_id": referrer_id,
        "buyer_id": buyer_id,
        "message": "Referral applied successfully",
    }


@router.get(
    "/revenue/referrals/{referrer_id}/stats",
    response_model=ReferralStatsResponse,
)
async def get_referral_statistics(
    request: Request,
    referrer_id: str = Path(..., description="Referrer user ID"),
):
    """Get referral statistics for a user."""
    stats = get_referral_stats(referrer_id)
    return ReferralStatsResponse(**stats)


# =============================================================================
# Admin / Platform
# =============================================================================


@router.get(
    "/revenue/admin/summary",
    response_model=PlatformRevenueSummaryResponse,
)
async def get_platform_revenue_summary(request: Request):
    """Get platform-wide revenue summary (admin)."""
    summary = get_platform_summary()
    return PlatformRevenueSummaryResponse(**summary)


@router.get("/revenue/status", response_model=RevenueStatusResponse)
async def revenue_system_status(request: Request):
    """Get revenue sharing system status."""
    status = get_revenue_status()
    return RevenueStatusResponse(**status)


