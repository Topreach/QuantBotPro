"""
Billing Models
==============
Pydantic models for the Billing & Subscription API.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class SubscriptionResponse(BaseModel):
    """A user's subscription."""

    user_id: str
    tier: str
    status: str
    start_date: datetime
    end_date: Optional[datetime] = None
    auto_renew: bool = True
    trial_end: Optional[datetime] = None
    features: Dict[str, Any] = Field(default_factory=dict)


class CreateSubscriptionRequest(BaseModel):
    """Request to create a subscription."""

    user_id: str = Field(..., min_length=1)
    tier: str = Field(..., pattern="^(free|starter|pro|enterprise)$")
    is_trial: bool = False


class UpgradeSubscriptionRequest(BaseModel):
    """Request to upgrade/downgrade a subscription."""

    tier: str = Field(..., pattern="^(free|starter|pro|enterprise)$")


class TierInfoResponse(BaseModel):
    """Information about a subscription tier."""

    tier: str
    price_monthly: float
    features: Dict[str, Any]


class BillingStatusResponse(BaseModel):
    """Billing system status."""

    total_subscriptions: int
    active_subscriptions: int
    tier_breakdown: Dict[str, int]


class UsageSummaryResponse(BaseModel):
    """Usage summary for a user."""

    user_id: str
    period_hours: int
    total_usage: float
    by_metric: Dict[str, float]
    peak_hour: Optional[int] = None
    peak_usage: float = 0


class UsageStatusResponse(BaseModel):
    """Usage tracker status."""

    total_records: int
    recent_requests_1h: int
    unique_users: int


# =============================================================================
# Crypto Payment Models
# =============================================================================


class CryptoPaymentRequest(BaseModel):
    """Request to initiate a crypto payment."""

    user_id: str = Field(..., min_length=1, description="User identifier")
    tier: str = Field(
        ..., pattern="^(starter|pro|enterprise)$",
        description="Subscription tier to purchase",
    )
    currency: str = Field(
        ..., pattern="^(USDT|USDC|BNB)$",
        description="Crypto currency for payment",
    )
    method: str = Field(
        ..., pattern="^(onchain|exchange)$",
        description="Payment method: onchain or exchange transfer",
    )
    network: Optional[str] = Field(
        None, pattern="^(bep20|erc20)$",
        description="Blockchain network (required for onchain)",
    )
    exchange: Optional[str] = Field(
        None, pattern="^(binance|okx|coinbase)$",
        description="Exchange name (required for exchange transfers)",
    )
    duration_days: int = Field(
        30, ge=1, le=365,
        description="Subscription duration in days",
    )


class CryptoPaymentResponse(BaseModel):
    """Response after initiating a crypto payment."""

    payment_id: str
    user_id: str
    currency: str
    amount: float
    fiat_equivalent: float
    tier: str
    duration_days: int
    method: str
    network: str
    status: str
    wallet_address: Optional[str] = None
    exchange: Optional[str] = None
    qr_code_data: Optional[str] = None
    created_at: str
    expires_at: str


class CryptoPaymentConfirmRequest(BaseModel):
    """Request to confirm a crypto payment."""

    payment_id: str = Field(..., min_length=1, description="Payment ID to confirm")
    tx_hash: Optional[str] = Field(
        None, description="Blockchain transaction hash (for onchain)",
    )
    exchange_tx_id: Optional[str] = Field(
        None, description="Exchange transfer ID (for exchange transfers)",
    )


class CryptoPaymentStatusResponse(BaseModel):
    """Crypto payment status."""

    payment_id: str
    status: str
    confirmations: int = 0
    confirmed_at: Optional[str] = None
    expires_at: Optional[str] = None
    is_expired: bool = False


class CryptoPricingResponse(BaseModel):
    """Crypto-equivalent pricing for a tier."""

    tier: str
    usd_price: float
    prices: Dict[str, float]


class CryptoPaymentListResponse(BaseModel):
    """List of crypto payments."""

    payments: List[Dict[str, Any]]
    total: int
