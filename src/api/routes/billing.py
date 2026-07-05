"""
Billing Routes
==============
REST API endpoints for Subscription & Billing management.
Provides subscription CRUD, tier information, usage tracking,
and crypto payment processing.
"""

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request

from api.middleware import UnauthorizedException, get_current_user
from api.models.billing import (
    BillingStatusResponse,
    CreateSubscriptionRequest,
    CryptoPaymentConfirmRequest,
    CryptoPaymentListResponse,
    CryptoPaymentRequest,
    CryptoPaymentResponse,
    CryptoPaymentStatusResponse,
    CryptoPricingResponse,
    SubscriptionResponse,
    TierInfoResponse,
    UpgradeSubscriptionRequest,
    UsageStatusResponse,
    UsageSummaryResponse,
)
from api.services.billing_service import (
    cancel_subscription,
    confirm_crypto_payment,
    create_subscription,
    downgrade_subscription,
    expire_stale_crypto_payments,
    get_all_crypto_payments,
    get_all_tiers,
    get_billing_status,
    get_crypto_gateway_status,
    get_crypto_payment_status,
    get_crypto_pricing,
    get_pending_crypto_payments,
    get_subscription,
    get_usage_status,
    get_usage_summary,
    get_user_crypto_payments,
    initiate_crypto_payment,
    track_usage,
    upgrade_subscription,
)

logger = logging.getLogger(__name__)
router = APIRouter()


# =============================================================================
# Subscription Endpoints
# =============================================================================


@router.post("/subscriptions", response_model=SubscriptionResponse)
async def create_billing_subscription(
    request: Request,
    body: CreateSubscriptionRequest,
    user: Dict[str, Any] = Depends(get_current_user),
):
    """
    Create a new subscription for a user.

    Supports Free, Starter (29 USDT/mo), Pro (99 USDT/mo), and
    Enterprise (499 USDT/mo) tiers. Optional 14-day trial.
    """
    sub = create_subscription(
        user_id=body.user_id,
        tier=body.tier,
        is_trial=body.is_trial,
    )
    if sub is None:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid tier: {body.tier}",
        )
    return SubscriptionResponse(**sub)


@router.get("/subscriptions/{user_id}", response_model=SubscriptionResponse)
async def get_billing_subscription(
    request: Request,
    user_id: str = Path(..., description="User ID"),
    user: Dict[str, Any] = Depends(get_current_user),
):
    """Get a user's subscription details."""
    sub = get_subscription(user_id=user_id)
    if sub is None:
        raise HTTPException(
            status_code=404,
            detail=f"Subscription not found for user: {user_id}",
        )
    return SubscriptionResponse(**sub)


@router.put("/subscriptions/{user_id}/upgrade", response_model=SubscriptionResponse)
async def upgrade_billing_subscription(
    request: Request,
    body: UpgradeSubscriptionRequest,
    user_id: str = Path(..., description="User ID"),
    user: Dict[str, Any] = Depends(get_current_user),
):
    """Upgrade a user's subscription tier."""
    sub = upgrade_subscription(user_id=user_id, new_tier=body.tier)
    if sub is None:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot upgrade to tier: {body.tier}",
        )
    return SubscriptionResponse(**sub)


@router.put("/subscriptions/{user_id}/downgrade", response_model=SubscriptionResponse)
async def downgrade_billing_subscription(
    request: Request,
    body: UpgradeSubscriptionRequest,
    user_id: str = Path(..., description="User ID"),
    user: Dict[str, Any] = Depends(get_current_user),
):
    """Downgrade a user's subscription tier."""
    sub = downgrade_subscription(user_id=user_id, new_tier=body.tier)
    if sub is None:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot downgrade to tier: {body.tier}",
        )
    return SubscriptionResponse(**sub)


@router.delete("/subscriptions/{user_id}")
async def cancel_billing_subscription(
    request: Request,
    user_id: str = Path(...),
    user: Dict[str, Any] = Depends(get_current_user),
):
    """Cancel a user's subscription."""
    success = cancel_subscription(user_id=user_id)
    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"Subscription not found for user: {user_id}",
        )
    return {"message": f"Subscription cancelled for user: {user_id}"}


@router.get("/tiers", response_model=list[TierInfoResponse])
async def list_tiers(request: Request):
    """Get information about all available subscription tiers."""
    tiers = get_all_tiers()
    return [TierInfoResponse(**t) for t in tiers]


@router.get("/usage/{user_id}", response_model=UsageSummaryResponse)
async def get_user_usage(
    request: Request,
    user_id: str = Path(...),
    hours: int = Query(24, ge=1, le=720),
    user: Dict[str, Any] = Depends(get_current_user),
):
    """Get usage summary for a user."""
    summary = get_usage_summary(user_id=user_id, hours=hours)
    return UsageSummaryResponse(**summary)


@router.post("/usage/track")
async def track_usage_event(
    request: Request,
    user_id: str = Query(...),
    metric: str = Query(...),
    value: float = Query(1.0, ge=0),
    user: Dict[str, Any] = Depends(get_current_user),
):
    """Track a usage event for a user."""
    record = track_usage(
        user_id=user_id,
        metric=metric,
        value=value,
    )
    if record is None:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid metric: {metric}",
        )
    return record


@router.get("/status", response_model=BillingStatusResponse)
async def billing_status(request: Request):
    """Get the status of the Billing system."""
    status = get_billing_status()
    return BillingStatusResponse(**status)


@router.get("/usage/status", response_model=UsageStatusResponse)
async def usage_status(request: Request):
    """Get the status of the Usage Tracker."""
    status = get_usage_status()
    return UsageStatusResponse(**status)


# =============================================================================
# Crypto Payment Endpoints
# =============================================================================


@router.post("/crypto/payment", response_model=CryptoPaymentResponse)
async def initiate_crypto_payment_endpoint(
    request: Request,
    body: CryptoPaymentRequest,
    user: Dict[str, Any] = Depends(get_current_user),
):
    """
    Initiate a crypto payment for a subscription.

    Supports payments in USDT, USDC, or BNB via:
    - On-chain transfer (BEP-20 or ERC-20)
    - Exchange internal transfer (Binance, OKX, Coinbase)

    Returns wallet address for on-chain or exchange instructions.
    """
    result = initiate_crypto_payment(
        user_id=body.user_id,
        tier=body.tier,
        currency=body.currency,
        method=body.method,
        network=body.network,
        exchange=body.exchange,
        duration_days=body.duration_days,
    )
    if result is None:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Cannot initiate payment: "
                f"tier={body.tier}, currency={body.currency}, method={body.method}"
            ),
        )
    return CryptoPaymentResponse(**result)


@router.post("/crypto/confirm", response_model=CryptoPaymentResponse)
async def confirm_crypto_payment_endpoint(
    request: Request,
    body: CryptoPaymentConfirmRequest,
    user: Dict[str, Any] = Depends(get_current_user),
):
    """
    Confirm a crypto payment after transaction verification.

    For on-chain payments, provide the transaction hash (tx_hash).
    For exchange transfers, provide the exchange transfer ID (exchange_tx_id).
    On confirmation, the user's subscription is activated.
    """
    result = await confirm_crypto_payment(
        payment_id=body.payment_id,
        tx_hash=body.tx_hash,
        exchange_tx_id=body.exchange_tx_id,
    )
    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"Payment not found or verification failed: {body.payment_id}",
        )
    return CryptoPaymentResponse(**result)


@router.get(
    "/crypto/status/{payment_id}",
    response_model=CryptoPaymentStatusResponse,
)
async def get_crypto_payment_status_endpoint(
    request: Request,
    payment_id: str = Path(..., description="Payment ID"),
    user: Dict[str, Any] = Depends(get_current_user),
):
    """Get the status of a crypto payment."""
    status = get_crypto_payment_status(payment_id=payment_id)
    if status is None:
        raise HTTPException(
            status_code=404,
            detail=f"Payment not found: {payment_id}",
        )
    return CryptoPaymentStatusResponse(**status)


@router.get("/crypto/pricing", response_model=list[CryptoPricingResponse])
async def get_crypto_pricing_endpoint(request: Request, user: Dict[str, Any] = Depends(get_current_user)):
    """
    Get crypto-equivalent pricing for all subscription tiers.

    Returns prices in USDT, USDC, and BNB for each paid tier.
    """
    pricing = get_crypto_pricing()
    return [CryptoPricingResponse(**p) for p in pricing]


@router.get(
    "/crypto/payments/{user_id}",
    response_model=CryptoPaymentListResponse,
)
async def get_user_crypto_payments_endpoint(
    request: Request,
    user_id: str = Path(..., description="User ID"),
    limit: int = Query(50, ge=1, le=200),
    user: Dict[str, Any] = Depends(get_current_user),
):
    """Get all crypto payments for a user."""
    payments = get_user_crypto_payments(user_id=user_id, limit=limit)
    return CryptoPaymentListResponse(payments=payments, total=len(payments))


@router.get("/crypto/pending", response_model=CryptoPaymentListResponse)
async def get_pending_crypto_payments_endpoint(request: Request, user: Dict[str, Any] = Depends(get_current_user)):
    """Get all pending crypto payments (admin)."""
    payments = get_pending_crypto_payments()
    return CryptoPaymentListResponse(payments=payments, total=len(payments))


@router.get("/crypto/all", response_model=CryptoPaymentListResponse)
async def get_all_crypto_payments_endpoint(
    request: Request,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    user: Dict[str, Any] = Depends(get_current_user),
):
    """Get all crypto payments (admin)."""
    payments = get_all_crypto_payments(limit=limit, offset=offset)
    return CryptoPaymentListResponse(payments=payments, total=len(payments))


@router.post("/crypto/expire")
async def expire_stale_payments_endpoint(request: Request, user: Dict[str, Any] = Depends(get_current_user)):
    """Expire all stale pending payments (admin)."""
    count = expire_stale_crypto_payments()
    return {"expired_count": count, "message": f"Expired {count} stale payment(s)"}


@router.get("/crypto/status", response_model=Dict[str, Any])
async def crypto_gateway_status_endpoint(request: Request, user: Dict[str, Any] = Depends(get_current_user)):
    """Get crypto payment gateway status."""
    status = get_crypto_gateway_status()
    return status
