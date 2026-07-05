"""
Subscription Manager
====================
Subscription tier management, plan features, and billing lifecycle.
Supports Free, Starter, Pro, and Enterprise tiers with
feature-based access control.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class SubscriptionTier(Enum):
    """Available subscription tiers."""

    FREE = "free"
    STARTER = "starter"
    PRO = "pro"
    ENTERPRISE = "enterprise"


class SubscriptionStatus(Enum):
    """Status of a subscription."""

    ACTIVE = "active"
    TRIAL = "trial"
    EXPIRED = "expired"
    CANCELLED = "cancelled"
    PAST_DUE = "past_due"


# Feature definitions per tier
TIER_FEATURES: Dict[SubscriptionTier, Dict[str, Any]] = {
    SubscriptionTier.FREE: {
        "max_signals_per_day": 10,
        "max_whale_alerts": 5,
        "max_portfolio_value": 10000,
        "historical_data_days": 7,
        "webhook_endpoints": 0,
        "api_rate_limit": 10,  # requests per minute
        "real_time_data": False,
        "advanced_analytics": False,
        "api_access": True,
        "support_level": "community",
    },
    SubscriptionTier.STARTER: {
        "max_signals_per_day": 100,
        "max_whale_alerts": 50,
        "max_portfolio_value": 100000,
        "historical_data_days": 30,
        "webhook_endpoints": 2,
        "api_rate_limit": 60,
        "real_time_data": True,
        "advanced_analytics": False,
        "api_access": True,
        "support_level": "email",
    },
    SubscriptionTier.PRO: {
        "max_signals_per_day": 1000,
        "max_whale_alerts": 500,
        "max_portfolio_value": 1000000,
        "historical_data_days": 365,
        "webhook_endpoints": 10,
        "api_rate_limit": 300,
        "real_time_data": True,
        "advanced_analytics": True,
        "api_access": True,
        "support_level": "priority",
    },
    SubscriptionTier.ENTERPRISE: {
        "max_signals_per_day": 10000,
        "max_whale_alerts": 5000,
        "max_portfolio_value": 10000000,
        "historical_data_days": 1095,  # 3 years
        "webhook_endpoints": 50,
        "api_rate_limit": 1000,
        "real_time_data": True,
        "advanced_analytics": True,
        "api_access": True,
        "support_level": "dedicated",
    },
}

# Pricing (monthly, USDT)
TIER_PRICING: Dict[SubscriptionTier, float] = {
    SubscriptionTier.FREE: 0.0,
    SubscriptionTier.STARTER: 29.0,
    SubscriptionTier.PRO: 99.0,
    SubscriptionTier.ENTERPRISE: 499.0,
}


@dataclass
class Subscription:
    """A user's subscription."""

    user_id: str
    tier: SubscriptionTier
    status: SubscriptionStatus
    start_date: datetime
    end_date: Optional[datetime] = None
    auto_renew: bool = True
    trial_end: Optional[datetime] = None
    features: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "user_id": self.user_id,
            "tier": self.tier.value,
            "status": self.status.value,
            "start_date": self.start_date.isoformat(),
            "end_date": self.end_date.isoformat() if self.end_date else None,
            "auto_renew": self.auto_renew,
            "trial_end": self.trial_end.isoformat() if self.trial_end else None,
            "features": self.features,
        }

    def is_active(self) -> bool:
        """Check if subscription is currently active."""
        if self.status in (SubscriptionStatus.ACTIVE, SubscriptionStatus.TRIAL):
            if self.end_date and datetime.utcnow() > self.end_date:
                return False
            return True
        return False

    def has_feature(self, feature: str) -> bool:
        """Check if subscription has a specific feature."""
        return self.features.get(feature, False)


class SubscriptionManager:
    """
    Subscription lifecycle manager.

    Handles plan upgrades/downgrades, renewals, cancellations,
    and feature-based access control.
    """

    def __init__(self):
        self._subscriptions: Dict[str, Subscription] = {}
        logger.info("SubscriptionManager initialized")

    def create_subscription(
        self,
        user_id: str,
        tier: SubscriptionTier,
        is_trial: bool = False,
    ) -> Subscription:
        """
        Create a new subscription for a user.

        Args:
            user_id: Unique user identifier
            tier: Subscription tier
            is_trial: Whether to start with a trial period

        Returns:
            The created Subscription
        """
        now = datetime.utcnow()

        if is_trial and tier == SubscriptionTier.FREE:
            # Free tier doesn't get a trial
            is_trial = False

        if is_trial:
            status = SubscriptionStatus.TRIAL
            trial_end = now + timedelta(days=14)  # 14-day trial
            end_date = trial_end
        else:
            status = SubscriptionStatus.ACTIVE
            trial_end = None
            end_date = now + timedelta(days=30)  # Monthly billing

        features = dict(TIER_FEATURES.get(tier, {}))

        subscription = Subscription(
            user_id=user_id,
            tier=tier,
            status=status,
            start_date=now,
            end_date=end_date,
            auto_renew=True,
            trial_end=trial_end,
            features=features,
        )

        self._subscriptions[user_id] = subscription
        logger.info(
            f"Subscription created: {user_id} -> {tier.value} "
            f"({'trial' if is_trial else 'paid'})"
        )
        return subscription

    def get_subscription(self, user_id: str) -> Optional[Subscription]:
        """Get a user's subscription."""
        return self._subscriptions.get(user_id)

    def upgrade_tier(
        self,
        user_id: str,
        new_tier: SubscriptionTier,
    ) -> Optional[Subscription]:
        """
        Upgrade a user's subscription tier.

        Args:
            user_id: User to upgrade
            new_tier: Target tier (must be higher than current)

        Returns:
            Updated Subscription or None if not found
        """
        sub = self._subscriptions.get(user_id)
        if sub is None:
            logger.warning(f"Cannot upgrade: user {user_id} not found")
            return None

        tier_order = list(SubscriptionTier)
        current_idx = tier_order.index(sub.tier)
        new_idx = tier_order.index(new_tier)

        if new_idx <= current_idx:
            logger.warning(
                f"Cannot downgrade via upgrade_tier. "
                f"Use downgrade_tier instead."
            )
            return None

        sub.tier = new_tier
        sub.features = dict(TIER_FEATURES.get(new_tier, {}))
        sub.status = SubscriptionStatus.ACTIVE

        # Prorate: extend end date by remaining days
        if sub.end_date:
            remaining = (sub.end_date - datetime.utcnow()).days
            sub.end_date = datetime.utcnow() + timedelta(
                days=max(remaining, 30)
            )

        logger.info(f"Subscription upgraded: {user_id} -> {new_tier.value}")
        return sub

    def downgrade_tier(
        self,
        user_id: str,
        new_tier: SubscriptionTier,
    ) -> Optional[Subscription]:
        """
        Downgrade a user's subscription tier.

        Args:
            user_id: User to downgrade
            new_tier: Target tier (must be lower than current)

        Returns:
            Updated Subscription or None if not found
        """
        sub = self._subscriptions.get(user_id)
        if sub is None:
            return None

        tier_order = list(SubscriptionTier)
        current_idx = tier_order.index(sub.tier)
        new_idx = tier_order.index(new_tier)

        if new_idx >= current_idx:
            logger.warning(
                f"Cannot upgrade via downgrade_tier. "
                f"Use upgrade_tier instead."
            )
            return None

        sub.tier = new_tier
        sub.features = dict(TIER_FEATURES.get(new_tier, {}))
        logger.info(f"Subscription downgraded: {user_id} -> {new_tier.value}")
        return sub

    def cancel_subscription(self, user_id: str) -> bool:
        """Cancel a subscription (stops auto-renewal)."""
        sub = self._subscriptions.get(user_id)
        if sub is None:
            return False

        sub.auto_renew = False
        sub.status = SubscriptionStatus.CANCELLED
        logger.info(f"Subscription cancelled: {user_id}")
        return True

    def activate_subscription(
        self,
        user_id: str,
        tier: str,
        duration_days: int = 30,
    ) -> Optional[Subscription]:
        """
        Activate a subscription after successful payment.

        Used by the crypto payment gateway to immediately activate
        a subscription upon payment confirmation.

        Args:
            user_id: User to activate
            tier: Tier name (starter, pro, enterprise)
            duration_days: Subscription duration in days

        Returns:
            Activated Subscription or None if tier invalid
        """
        try:
            tier_enum = SubscriptionTier(tier)
        except ValueError:
            logger.error(f"Invalid tier for activation: {tier}")
            return None

        now = datetime.utcnow()

        # Check if user already has a subscription
        existing = self._subscriptions.get(user_id)
        if existing:
            # Upgrade existing subscription
            existing.tier = tier_enum
            existing.status = SubscriptionStatus.ACTIVE
            existing.features = dict(TIER_FEATURES.get(tier_enum, {}))
            existing.end_date = now + timedelta(days=duration_days)
            existing.auto_renew = True
            logger.info(
                f"Subscription upgraded via payment: "
                f"{user_id} -> {tier_enum.value}"
            )
            return existing

        # Create new subscription
        features = dict(TIER_FEATURES.get(tier_enum, {}))
        subscription = Subscription(
            user_id=user_id,
            tier=tier_enum,
            status=SubscriptionStatus.ACTIVE,
            start_date=now,
            end_date=now + timedelta(days=duration_days),
            auto_renew=True,
            features=features,
        )
        self._subscriptions[user_id] = subscription
        logger.info(
            f"Subscription activated via payment: "
            f"{user_id} -> {tier_enum.value}"
        )
        return subscription

    def renew_subscription(self, user_id: str) -> Optional[Subscription]:
        """Renew a subscription for another billing period."""
        sub = self._subscriptions.get(user_id)
        if sub is None:
            return None

        if not sub.auto_renew:
            logger.warning(f"Auto-renew disabled for {user_id}")
            return None

        now = datetime.utcnow()
        sub.start_date = now
        sub.end_date = now + timedelta(days=30)
        sub.status = SubscriptionStatus.ACTIVE

        logger.info(f"Subscription renewed: {user_id} -> {sub.tier.value}")
        return sub

    def check_feature_access(
        self,
        user_id: str,
        feature: str,
    ) -> bool:
        """
        Check if a user has access to a specific feature.

        Args:
            user_id: User to check
            feature: Feature name to check

        Returns:
            True if user has access
        """
        sub = self._subscriptions.get(user_id)
        if sub is None:
            return False

        if not sub.is_active():
            return False

        return sub.features.get(feature, False)

    def get_tier_features(self, tier: SubscriptionTier) -> Dict[str, Any]:
        """Get the feature set for a given tier."""
        return dict(TIER_FEATURES.get(tier, {}))

    def get_tier_pricing(self, tier: SubscriptionTier) -> float:
        """Get the monthly price for a given tier."""
        return TIER_PRICING.get(tier, 0.0)

    def get_all_tiers(self) -> List[Dict[str, Any]]:
        """Get information about all available tiers."""
        tiers = []
        for tier in SubscriptionTier:
            tiers.append({
                "tier": tier.value,
                "price_monthly": TIER_PRICING.get(tier, 0.0),
                "features": TIER_FEATURES.get(tier, {}),
            })
        return tiers

    def get_status(self) -> Dict[str, Any]:
        """Get subscription manager status."""
        active = sum(
            1
            for s in self._subscriptions.values()
            if s.is_active()
        )
        return {
            "total_subscriptions": len(self._subscriptions),
            "active_subscriptions": active,
            "tier_breakdown": {
                tier.value: sum(
                    1 for s in self._subscriptions.values() if s.tier == tier
                )
                for tier in SubscriptionTier
            },
        }
