"""
Revenue Sharing Models
======================
Pydantic models for the Strategy Marketplace Revenue Sharing API.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class RevenueSplitResponse(BaseModel):
    """Revenue split calculation result."""

    author_share: float = Field(..., description="Author's earnings")
    platform_fee: float = Field(..., description="Platform fee")
    referral_share: float = Field(0.0, description="Referral earnings")
    total: float = Field(..., description="Total purchase price")


class RevenueRecordResponse(BaseModel):
    """A revenue record from a strategy sale."""

    record_id: str
    strategy_id: str
    strategy_name: str
    author_id: str
    buyer_id: str
    purchase_price: float
    platform_fee: float
    author_earnings: float
    referral_earnings: float = 0.0
    referrer_id: Optional[str] = None
    created_at: str
    period: str


class AuthorRevenueSummaryResponse(BaseModel):
    """Comprehensive revenue summary for an author."""

    author_id: str
    total_earnings: float = 0.0
    pending_balance: float = 0.0
    total_paid_out: float = 0.0
    total_sales: int = 0
    total_referrals: int = 0
    referral_earnings: float = 0.0
    strategies: Dict[str, Any] = Field(default_factory=dict)
    recent_records: List[Dict[str, Any]] = Field(default_factory=list)


class PayoutRequest(BaseModel):
    """Request to initiate a payout."""

    author_id: str = Field(..., min_length=1, description="Author user ID")


class PayoutProcessRequest(BaseModel):
    """Request to process a payout (admin)."""

    payout_id: str = Field(..., min_length=1, description="Payout ID to process")


class PayoutRecordResponse(BaseModel):
    """A payout record."""

    payout_id: str
    author_id: str
    amount: float
    status: str
    period_start: str
    period_end: str
    strategy_breakdown: Dict[str, Any] = Field(default_factory=dict)
    created_at: str
    processed_at: Optional[str] = None
    notes: Optional[str] = None


class ReferralLinkResponse(BaseModel):
    """Response after creating a referral link."""

    referral_code: str
    referrer_id: str


class ReferralStatsResponse(BaseModel):
    """Referral statistics for a user."""

    total_referrals: int = 0
    active_referrals: int = 0
    total_earnings: float = 0.0
    referral_code: Optional[str] = None


class PlatformRevenueSummaryResponse(BaseModel):
    """Platform-wide revenue summary (admin view)."""

    total_revenue: float = 0.0
    total_platform_fees: float = 0.0
    total_author_balances: float = 0.0
    total_paid_out: float = 0.0
    total_sales: int = 0
    total_authors: int = 0
    total_pending_payouts: int = 0
    top_strategies: List[Dict[str, Any]] = Field(default_factory=list)
    top_authors: List[Dict[str, Any]] = Field(default_factory=list)


class RevenueStatusResponse(BaseModel):
    """Revenue sharing system status."""

    total_revenue_records: int = 0
    total_payout_records: int = 0
    total_pending_balances: float = 0.0
    total_authors_with_balance: int = 0
    config: Dict[str, Any] = Field(default_factory=dict)
