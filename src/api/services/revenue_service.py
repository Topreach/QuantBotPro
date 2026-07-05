"""
Revenue Sharing Service
=======================
Business logic layer connecting the revenue sharing engine to the API.
"""

import logging
from typing import Any, Dict, List, Optional

from billing.revenue_sharing import (
    RevenueSharingEngine,
    RevenueShareConfig,
    RevenuePeriod,
)

logger = logging.getLogger(__name__)

# Singleton instance
_revenue_engine: Optional[RevenueSharingEngine] = None


def get_revenue_engine() -> RevenueSharingEngine:
    """Get or create the revenue sharing engine singleton."""
    global _revenue_engine
    if _revenue_engine is None:
        config = RevenueShareConfig(
            author_share_pct=70.0,
            platform_fee_pct=20.0,
            referral_share_pct=10.0,
            min_payout_amount=10.0,
            payout_period=RevenuePeriod.MONTHLY,
            payout_day=1,
        )
        _revenue_engine = RevenueSharingEngine(config)
    return _revenue_engine


def calculate_split(
    purchase_price: float,
    referrer_id: Optional[str] = None,
) -> Dict[str, float]:
    """Calculate revenue split for a strategy sale."""
    engine = get_revenue_engine()
    return engine.calculate_revenue_split(purchase_price, referrer_id)


def record_sale(
    record_id: str,
    strategy_id: str,
    strategy_name: str,
    author_id: str,
    buyer_id: str,
    purchase_price: float,
    referrer_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Record a strategy sale and calculate revenue distribution."""
    engine = get_revenue_engine()
    record = engine.record_sale(
        record_id=record_id,
        strategy_id=strategy_id,
        strategy_name=strategy_name,
        author_id=author_id,
        buyer_id=buyer_id,
        purchase_price=purchase_price,
        referrer_id=referrer_id,
    )
    if record:
        return {
            "record_id": record.record_id,
            "strategy_id": record.strategy_id,
            "strategy_name": record.strategy_name,
            "author_id": record.author_id,
            "buyer_id": record.buyer_id,
            "purchase_price": record.purchase_price,
            "platform_fee": record.platform_fee,
            "author_earnings": record.author_earnings,
            "referral_earnings": record.referral_earnings,
            "referrer_id": record.referrer_id,
            "created_at": record.created_at,
            "period": record.period,
        }
    return None


def get_author_summary(author_id: str) -> Dict[str, Any]:
    """Get comprehensive revenue summary for an author."""
    engine = get_revenue_engine()
    return engine.get_author_summary(author_id)


def get_author_revenue_records(author_id: str) -> List[Dict[str, Any]]:
    """Get all revenue records for an author."""
    engine = get_revenue_engine()
    records = engine.get_author_revenue_records(author_id)
    return [
        {
            "record_id": r.record_id,
            "strategy_id": r.strategy_id,
            "strategy_name": r.strategy_name,
            "author_id": r.author_id,
            "buyer_id": r.buyer_id,
            "purchase_price": r.purchase_price,
            "platform_fee": r.platform_fee,
            "author_earnings": r.author_earnings,
            "referral_earnings": r.referral_earnings,
            "referrer_id": r.referrer_id,
            "created_at": r.created_at,
            "period": r.period,
        }
        for r in records
    ]


def get_author_payouts(author_id: str) -> List[Dict[str, Any]]:
    """Get all payout records for an author."""
    engine = get_revenue_engine()
    payouts = engine.get_author_payouts(author_id)
    return [
        {
            "payout_id": p.payout_id,
            "author_id": p.author_id,
            "amount": p.amount,
            "status": p.status.value,
            "period_start": p.period_start,
            "period_end": p.period_end,
            "strategy_breakdown": p.strategy_breakdown,
            "created_at": p.created_at,
            "processed_at": p.processed_at,
            "notes": p.notes,
        }
        for p in payouts
    ]


def get_pending_balance(author_id: str) -> float:
    """Get pending revenue balance for an author."""
    engine = get_revenue_engine()
    return engine.get_pending_balance(author_id)


def request_payout(author_id: str) -> Optional[Dict[str, Any]]:
    """Request a payout for an author."""
    engine = get_revenue_engine()
    payout = engine.request_payout(author_id)
    if payout:
        return {
            "payout_id": payout.payout_id,
            "author_id": payout.author_id,
            "amount": payout.amount,
            "status": payout.status.value,
            "period_start": payout.period_start,
            "period_end": payout.period_end,
            "strategy_breakdown": payout.strategy_breakdown,
            "created_at": payout.created_at,
            "processed_at": payout.processed_at,
            "notes": payout.notes,
        }
    return None


def process_payout(payout_id: str) -> bool:
    """Process a pending payout."""
    engine = get_revenue_engine()
    return engine.process_payout(payout_id)


def cancel_payout(payout_id: str) -> bool:
    """Cancel a pending payout."""
    engine = get_revenue_engine()
    return engine.cancel_payout(payout_id)


def create_referral_link(referrer_id: str) -> str:
    """Create a referral link for a user."""
    engine = get_revenue_engine()
    return engine.create_referral_link(referrer_id)


def get_referral_code(referrer_id: str) -> Optional[str]:
    """Get referral code for a user."""
    engine = get_revenue_engine()
    return engine.get_referral_code(referrer_id)


def use_referral(referral_code: str, buyer_id: str) -> Optional[str]:
    """Use a referral code and return referrer ID."""
    engine = get_revenue_engine()
    return engine.use_referral(referral_code, buyer_id)


def get_referral_stats(referrer_id: str) -> Dict[str, Any]:
    """Get referral statistics for a user."""
    engine = get_revenue_engine()
    return engine.get_referral_stats(referrer_id)


def get_platform_summary() -> Dict[str, Any]:
    """Get platform-wide revenue summary (admin)."""
    engine = get_revenue_engine()
    return engine.get_platform_revenue_summary()


def get_all_pending_payouts() -> List[Dict[str, Any]]:
    """Get all pending payouts."""
    engine = get_revenue_engine()
    payouts = engine.get_all_pending_payouts()
    return [
        {
            "payout_id": p.payout_id,
            "author_id": p.author_id,
            "amount": p.amount,
            "status": p.status.value,
            "period_start": p.period_start,
            "period_end": p.period_end,
            "strategy_breakdown": p.strategy_breakdown,
            "created_at": p.created_at,
            "processed_at": p.processed_at,
            "notes": p.notes,
        }
        for p in payouts
    ]


def get_revenue_status() -> Dict[str, Any]:
    """Get revenue sharing system status."""
    engine = get_revenue_engine()
    summary = engine.get_platform_revenue_summary()
    return {
        "total_revenue_records": len(engine._revenue_records),
        "total_payout_records": len(engine._payout_records),
        "total_pending_balances": summary["total_author_balances"],
        "total_authors_with_balance": len(
            [b for b in engine._author_balances.values() if b > 0]
        ),
        "config": {
            "author_share_pct": engine.config.author_share_pct,
            "platform_fee_pct": engine.config.platform_fee_pct,
            "referral_share_pct": engine.config.referral_share_pct,
            "min_payout_amount": engine.config.min_payout_amount,
            "payout_period": engine.config.payout_period.value,
        },
    }
