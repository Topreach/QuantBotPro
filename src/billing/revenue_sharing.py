"""
Revenue Sharing Engine
======================
Manages revenue distribution for published marketplace strategies.
Handles platform fees, author payouts, referral commissions,
and payout scheduling.

Phase 3: Commercial Platform — Strategy Marketplace Revenue Sharing
"""

import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class PayoutStatus(Enum):
    """Status of a payout record."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class RevenuePeriod(Enum):
    """Payout period for revenue distribution."""

    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"


@dataclass
class RevenueShareConfig:
    """
    Revenue sharing configuration.

    Default split:
    - Author: 70% of sale price
    - Platform: 20% platform fee
    - Referral: 10% referral commission
    """

    author_share_pct: float = 70.0
    platform_fee_pct: float = 20.0
    referral_share_pct: float = 10.0
    min_payout_amount: float = 10.0
    payout_period: RevenuePeriod = RevenuePeriod.MONTHLY
    payout_day: int = 1  # Day of month for monthly payouts


@dataclass
class RevenueRecord:
    """
    A single revenue event from a strategy sale.

    Tracks the financial details of each purchase for
    accurate revenue distribution.
    """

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
    created_at: str = ""
    period: str = ""


@dataclass
class PayoutRecord:
    """
    A payout to a strategy author.

    Aggregates multiple revenue records into a single
    payout that can be disbursed.
    """

    payout_id: str
    author_id: str
    amount: float
    status: PayoutStatus = PayoutStatus.PENDING
    period_start: str = ""
    period_end: str = ""
    strategy_breakdown: Dict[str, float] = field(default_factory=dict)
    created_at: str = ""
    processed_at: Optional[str] = None
    notes: str = ""


class RevenueSharingEngine:
    """
    Core engine for marketplace revenue sharing.

    Handles:
    - Revenue calculation per sale
    - Revenue aggregation per author
    - Payout scheduling and processing
    - Referral commission tracking
    """

    def __init__(self, config: Optional[RevenueShareConfig] = None):
        self.config = config or RevenueShareConfig()
        self._lock = threading.Lock()

        # In-memory stores (replace with DB in production)
        self._revenue_records: Dict[str, RevenueRecord] = {}
        self._payout_records: Dict[str, PayoutRecord] = {}
        self._author_balances: Dict[str, float] = {}  # author_id -> pending balance
        self._referral_links: Dict[str, str] = {}  # referrer_id -> referral_code
        self._referral_usage: Dict[str, List[str]] = {}  # referral_code -> [buyer_ids]

    # =========================================================================
    # Revenue Calculation
    # =========================================================================

    def calculate_revenue_split(
        self,
        purchase_price: float,
        referrer_id: Optional[str] = None,
    ) -> Dict[str, float]:
        """
        Calculate revenue split for a strategy sale.

        Args:
            purchase_price: The price paid for the strategy
            referrer_id: Optional referrer who referred the buyer

        Returns:
            Dict with keys: author_earnings, platform_fee, referral_earnings
        """
        platform_fee = round(purchase_price * self.config.platform_fee_pct / 100.0, 2)

        if referrer_id:
            referral_earnings = round(
                purchase_price * self.config.referral_share_pct / 100.0, 2
            )
            author_earnings = round(
                purchase_price - platform_fee - referral_earnings, 2
            )
        else:
            referral_earnings = 0.0
            author_earnings = round(purchase_price - platform_fee, 2)

        return {
            "author_earnings": author_earnings,
            "platform_fee": platform_fee,
            "referral_earnings": referral_earnings,
        }

    def record_sale(
        self,
        record_id: str,
        strategy_id: str,
        strategy_name: str,
        author_id: str,
        buyer_id: str,
        purchase_price: float,
        referrer_id: Optional[str] = None,
    ) -> RevenueRecord:
        """
        Record a strategy sale and calculate revenue distribution.

        This is called when a user purchases a strategy from the marketplace.
        """
        split = self.calculate_revenue_split(purchase_price, referrer_id)

        now = datetime.utcnow().isoformat() + "Z"
        period = self._get_current_period()

        record = RevenueRecord(
            record_id=record_id,
            strategy_id=strategy_id,
            strategy_name=strategy_name,
            author_id=author_id,
            buyer_id=buyer_id,
            purchase_price=purchase_price,
            platform_fee=split["platform_fee"],
            author_earnings=split["author_earnings"],
            referral_earnings=split["referral_earnings"],
            referrer_id=referrer_id,
            created_at=now,
            period=period,
        )

        with self._lock:
            self._revenue_records[record_id] = record
            # Add to author's pending balance
            current_balance = self._author_balances.get(author_id, 0.0)
            self._author_balances[author_id] = round(
                current_balance + split["author_earnings"], 2
            )

        logger.info(
            f"Revenue recorded: strategy={strategy_id}, buyer={buyer_id}, "
            f"price={purchase_price}, author_earnings={split['author_earnings']}"
        )

        return record

    # =========================================================================
    # Payout Management
    # =========================================================================

    def get_pending_balance(self, author_id: str) -> float:
        """Get the pending revenue balance for an author."""
        return self._author_balances.get(author_id, 0.0)

    def get_author_revenue_records(
        self, author_id: str
    ) -> List[RevenueRecord]:
        """Get all revenue records for a specific author."""
        return [
            r
            for r in self._revenue_records.values()
            if r.author_id == author_id
        ]

    def get_author_payouts(self, author_id: str) -> List[PayoutRecord]:
        """Get all payout records for a specific author."""
        return [
            p
            for p in self._payout_records.values()
            if p.author_id == author_id
        ]

    def get_author_summary(self, author_id: str) -> Dict[str, Any]:
        """Get a comprehensive revenue summary for an author."""
        records = self.get_author_revenue_records(author_id)
        payouts = self.get_author_payouts(author_id)

        total_revenue = sum(r.author_earnings for r in records)
        total_paid = sum(
            p.amount
            for p in payouts
            if p.status == PayoutStatus.COMPLETED
        )
        pending_balance = self.get_pending_balance(author_id)
        total_sales = len(records)
        total_platform_fees = sum(r.platform_fee for r in records)

        # Strategy breakdown
        strategy_earnings: Dict[str, float] = {}
        for r in records:
            strategy_earnings[r.strategy_id] = (
                strategy_earnings.get(r.strategy_id, 0.0) + r.author_earnings
            )

        return {
            "author_id": author_id,
            "total_revenue": round(total_revenue, 2),
            "total_paid": round(total_paid, 2),
            "pending_balance": round(pending_balance, 2),
            "total_sales": total_sales,
            "total_platform_fees": round(total_platform_fees, 2),
            "strategy_earnings": {
                sid: round(amt, 2) for sid, amt in strategy_earnings.items()
            },
            "payout_count": len(payouts),
        }

    def request_payout(self, author_id: str) -> Optional[PayoutRecord]:
        """
        Request a payout for an author.

        Creates a payout record for the author's pending balance
        if it meets the minimum threshold.
        """
        balance = self.get_pending_balance(author_id)

        if balance < self.config.min_payout_amount:
            logger.warning(
                f"Payout request denied: author={author_id}, "
                f"balance={balance} < min={self.config.min_payout_amount}"
            )
            return None

        with self._lock:
            # Reset balance
            self._author_balances[author_id] = 0.0

            # Get strategy breakdown for this payout
            records = [
                r
                for r in self._revenue_records.values()
                if r.author_id == author_id
            ]
            strategy_breakdown: Dict[str, float] = {}
            for r in records:
                strategy_breakdown[r.strategy_id] = (
                    strategy_breakdown.get(r.strategy_id, 0.0)
                    + r.author_earnings
                )

            payout_id = f"po-{datetime.utcnow().strftime('%Y%m%d%H%M%S')}-{author_id[:8]}"
            now = datetime.utcnow().isoformat() + "Z"
            period_start, period_end = self._get_payout_period_range()

            payout = PayoutRecord(
                payout_id=payout_id,
                author_id=author_id,
                amount=round(balance, 2),
                status=PayoutStatus.PENDING,
                period_start=period_start,
                period_end=period_end,
                strategy_breakdown={
                    sid: round(amt, 2)
                    for sid, amt in strategy_breakdown.items()
                },
                created_at=now,
            )

            self._payout_records[payout_id] = payout

        logger.info(
            f"Payout requested: author={author_id}, "
            f"amount={balance}, payout_id={payout_id}"
        )

        return payout

    def process_payout(self, payout_id: str) -> bool:
        """
        Process a pending payout (mark as completed).

        In production, this would integrate with a payment provider
        to actually disburse funds.
        """
        payout = self._payout_records.get(payout_id)
        if not payout:
            logger.error(f"Payout not found: {payout_id}")
            return False

        if payout.status != PayoutStatus.PENDING:
            logger.warning(
                f"Payout {payout_id} already {payout.status.value}"
            )
            return False

        payout.status = PayoutStatus.COMPLETED
        payout.processed_at = datetime.utcnow().isoformat() + "Z"

        logger.info(f"Payout processed: {payout_id}, amount={payout.amount}")
        return True

    def cancel_payout(self, payout_id: str) -> bool:
        """Cancel a pending payout and restore the balance."""
        payout = self._payout_records.get(payout_id)
        if not payout:
            return False

        if payout.status != PayoutStatus.PENDING:
            return False

        payout.status = PayoutStatus.CANCELLED

        # Restore balance
        with self._lock:
            current = self._author_balances.get(payout.author_id, 0.0)
            self._author_balances[payout.author_id] = round(
                current + payout.amount, 2
            )

        logger.info(f"Payout cancelled: {payout_id}")
        return True

    # =========================================================================
    # Referral System
    # =========================================================================

    def create_referral_link(self, referrer_id: str) -> str:
        """Create a unique referral code for a user."""
        import hashlib

        code = hashlib.md5(
            f"{referrer_id}{datetime.utcnow().timestamp()}".encode()
        ).hexdigest()[:12]

        self._referral_links[referrer_id] = code
        self._referral_usage[code] = []

        logger.info(f"Referral link created: referrer={referrer_id}, code={code}")
        return code

    def get_referral_code(self, referrer_id: str) -> Optional[str]:
        """Get the referral code for a user."""
        return self._referral_links.get(referrer_id)

    def use_referral(self, referral_code: str, buyer_id: str) -> Optional[str]:
        """
        Use a referral code and return the referrer's ID.

        Returns None if the referral code is invalid.
        """
        for ref_id, code in self._referral_links.items():
            if code == referral_code:
                if buyer_id not in self._referral_usage.get(code, []):
                    self._referral_usage.setdefault(code, []).append(buyer_id)
                    logger.info(
                        f"Referral used: code={referral_code}, "
                        f"referrer={ref_id}, buyer={buyer_id}"
                    )
                return ref_id

        logger.warning(f"Invalid referral code: {referral_code}")
        return None

    def get_referral_stats(self, referrer_id: str) -> Dict[str, Any]:
        """Get referral statistics for a user."""
        code = self._referral_links.get(referrer_id)
        if not code:
            return {"referral_code": None, "total_referrals": 0, "earnings": 0.0}

        referred_users = self._referral_usage.get(code, [])
        earnings = sum(
            r.referral_earnings
            for r in self._revenue_records.values()
            if r.referrer_id == referrer_id
        )

        return {
            "referral_code": code,
            "total_referrals": len(referred_users),
            "referred_users": referred_users,
            "earnings": round(earnings, 2),
        }

    # =========================================================================
    # Admin / Reporting
    # =========================================================================

    def get_platform_revenue_summary(self) -> Dict[str, Any]:
        """Get platform-wide revenue summary (admin view)."""
        total_sales = len(self._revenue_records)
        total_revenue = sum(r.purchase_price for r in self._revenue_records.values())
        total_platform_fees = sum(
            r.platform_fee for r in self._revenue_records.values()
        )
        total_author_paid = sum(
            p.amount
            for p in self._payout_records.values()
            if p.status == PayoutStatus.COMPLETED
        )
        total_pending_payouts = sum(
            p.amount
            for p in self._payout_records.values()
            if p.status == PayoutStatus.PENDING
        )
        total_author_balances = sum(self._author_balances.values())

        # Top strategies by revenue
        strategy_revenue: Dict[str, float] = {}
        for r in self._revenue_records.values():
            strategy_revenue[r.strategy_id] = (
                strategy_revenue.get(r.strategy_id, 0.0) + r.purchase_price
            )
        top_strategies = sorted(
            strategy_revenue.items(), key=lambda x: x[1], reverse=True
        )[:10]

        return {
            "total_sales": total_sales,
            "total_revenue": round(total_revenue, 2),
            "total_platform_fees": round(total_platform_fees, 2),
            "total_author_paid": round(total_author_paid, 2),
            "total_pending_payouts": round(total_pending_payouts, 2),
            "total_author_balances": round(total_author_balances, 2),
            "total_authors": len(
                set(r.author_id for r in self._revenue_records.values())
            ),
            "total_payouts": len(self._payout_records),
            "top_strategies": [
                {"strategy_id": sid, "revenue": round(rev, 2)}
                for sid, rev in top_strategies
            ],
        }

    def get_all_pending_payouts(self) -> List[PayoutRecord]:
        """Get all payouts that are pending processing."""
        return [
            p
            for p in self._payout_records.values()
            if p.status == PayoutStatus.PENDING
        ]

    # =========================================================================
    # Internal Helpers
    # =========================================================================

    def _get_current_period(self) -> str:
        """Get the current period string based on config."""
        now = datetime.utcnow()
        if self.config.payout_period == RevenuePeriod.DAILY:
            return now.strftime("%Y-%m-%d")
        elif self.config.payout_period == RevenuePeriod.WEEKLY:
            iso = now.isocalendar()
            return f"{iso[0]}-W{iso[1]:02d}"
        else:
            return now.strftime("%Y-%m")

    def _get_payout_period_range(self) -> tuple:
        """Get the start and end of the current payout period."""
        now = datetime.utcnow()
        if self.config.payout_period == RevenuePeriod.DAILY:
            start = now.replace(hour=0, minute=0, second=0, microsecond=0)
            end = start + timedelta(days=1)
        elif self.config.payout_period == RevenuePeriod.WEEKLY:
            start = now - timedelta(days=now.weekday())
            start = start.replace(hour=0, minute=0, second=0, microsecond=0)
            end = start + timedelta(days=7)
        else:
            start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
            if now.month == 12:
                end = now.replace(year=now.year + 1, month=1, day=1)
            else:
                end = now.replace(month=now.month + 1, day=1)
            end = end.replace(hour=0, minute=0, second=0, microsecond=0)

        return (
            start.isoformat() + "Z",
            end.isoformat() + "Z",
        )
