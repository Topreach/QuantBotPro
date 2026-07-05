"""
Billing Service
===============
Business logic layer connecting the billing system to the API.
"""

import logging
from typing import Any, Dict, List, Optional

from billing.subscription_manager import (
    SubscriptionManager,
    SubscriptionTier,
)
from billing.usage_tracker import (
    UsageTracker,
    UsageMetric,
)
from billing.crypto_payment_gateway import (
    CryptoPaymentGateway,
)

logger = logging.getLogger(__name__)

# Singleton instances
_subscription_manager: Optional[SubscriptionManager] = None
_usage_tracker: Optional[UsageTracker] = None
_crypto_gateway: Optional[CryptoPaymentGateway] = None


def get_subscription_manager() -> SubscriptionManager:
    """Get or create the subscription manager singleton."""
    global _subscription_manager
    if _subscription_manager is None:
        _subscription_manager = SubscriptionManager()
    return _subscription_manager


def get_usage_tracker() -> UsageTracker:
    """Get or create the usage tracker singleton."""
    global _usage_tracker
    if _usage_tracker is None:
        _usage_tracker = UsageTracker()
    return _usage_tracker


def get_crypto_gateway() -> CryptoPaymentGateway:
    """Get or create the crypto payment gateway singleton."""
    global _crypto_gateway
    if _crypto_gateway is None:
        _crypto_gateway = CryptoPaymentGateway()
    return _crypto_gateway


def create_subscription(
    user_id: str,
    tier: str,
    is_trial: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Create a new subscription.

    Args:
        user_id: User identifier
        tier: Tier name (free, starter, pro, enterprise)
        is_trial: Whether to start with trial

    Returns:
        Subscription dict or None if tier invalid
    """
    try:
        tier_enum = SubscriptionTier(tier)
    except ValueError:
        logger.error(f"Invalid tier: {tier}")
        return None

    manager = get_subscription_manager()
    sub = manager.create_subscription(
        user_id=user_id,
        tier=tier_enum,
        is_trial=is_trial,
    )
    return sub.to_dict()


def get_subscription(user_id: str) -> Optional[Dict[str, Any]]:
    """Get a user's subscription."""
    manager = get_subscription_manager()
    sub = manager.get_subscription(user_id)
    return sub.to_dict() if sub else None


def upgrade_subscription(
    user_id: str,
    new_tier: str,
) -> Optional[Dict[str, Any]]:
    """Upgrade a user's subscription tier."""
    try:
        tier_enum = SubscriptionTier(new_tier)
    except ValueError:
        return None

    manager = get_subscription_manager()
    sub = manager.upgrade_tier(user_id=user_id, new_tier=tier_enum)
    return sub.to_dict() if sub else None


def downgrade_subscription(
    user_id: str,
    new_tier: str,
) -> Optional[Dict[str, Any]]:
    """Downgrade a user's subscription tier."""
    try:
        tier_enum = SubscriptionTier(new_tier)
    except ValueError:
        return None

    manager = get_subscription_manager()
    sub = manager.downgrade_tier(user_id=user_id, new_tier=tier_enum)
    return sub.to_dict() if sub else None


def cancel_subscription(user_id: str) -> bool:
    """Cancel a user's subscription."""
    manager = get_subscription_manager()
    return manager.cancel_subscription(user_id=user_id)


def get_all_tiers() -> List[Dict[str, Any]]:
    """Get information about all available tiers."""
    manager = get_subscription_manager()
    return manager.get_all_tiers()


def get_billing_status() -> Dict[str, Any]:
    """Get billing system status."""
    manager = get_subscription_manager()
    return manager.get_status()


def track_usage(
    user_id: str,
    metric: str,
    value: float = 1.0,
    metadata: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Track a usage event."""
    try:
        metric_enum = UsageMetric(metric)
    except ValueError:
        return None

    tracker = get_usage_tracker()
    record = tracker.track(
        user_id=user_id,
        metric=metric_enum,
        value=value,
        metadata=metadata,
    )
    return record.to_dict()


def get_usage_summary(
    user_id: str,
    hours: int = 24,
) -> Dict[str, Any]:
    """Get usage summary for a user."""
    tracker = get_usage_tracker()
    return tracker.get_usage_summary(user_id=user_id, hours=hours)


def get_usage_status() -> Dict[str, Any]:
    """Get usage tracker status."""
    tracker = get_usage_tracker()
    return tracker.get_status()


# =============================================================================
# Crypto Payment Service Functions
# =============================================================================


def initiate_crypto_payment(
    user_id: str,
    tier: str,
    currency: str,
    method: str,
    network: Optional[str] = None,
    exchange: Optional[str] = None,
    duration_days: int = 30,
) -> Optional[Dict[str, Any]]:
    """
    Initiate a crypto payment for a subscription.

    Args:
        user_id: User identifier
        tier: Subscription tier
        currency: Crypto currency (USDT, USDC, BNB)
        method: Payment method (onchain, exchange)
        network: Blockchain network (bep20, erc20)
        exchange: Exchange name (binance, okx, coinbase)
        duration_days: Subscription duration

    Returns:
        Payment dict with address/instructions, or None on error
    """
    gateway = get_crypto_gateway()
    result = gateway.initiate_payment(
        user_id=user_id,
        tier=tier,
        currency=currency,
        method=method,
        network=network,
        exchange=exchange,
        duration_days=duration_days,
    )
    if result is None:
        logger.error(
            f"Failed to initiate crypto payment: "
            f"user={user_id} tier={tier} currency={currency}"
        )
    return result


async def confirm_crypto_payment(
    payment_id: str,
    tx_hash: Optional[str] = None,
    exchange_tx_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Confirm a crypto payment and activate the subscription.

    Args:
        payment_id: Payment ID to confirm
        tx_hash: Blockchain transaction hash (onchain)
        exchange_tx_id: Exchange transfer ID (exchange)

    Returns:
        Updated payment dict, or None if not found
    """
    gateway = get_crypto_gateway()

    # Verify the transaction
    payment = gateway.get_payment(payment_id)
    if payment is None:
        logger.error(f"Payment not found: {payment_id}")
        return None

    if tx_hash:
        verification = await gateway.verify_onchain_transaction(
            tx_hash=tx_hash,
            expected_amount=payment["amount"],
            expected_currency=payment["currency"],
            network=payment.get("network", "bep20"),
        )
        if not verification.get("verified"):
            logger.error(f"On-chain verification failed for {payment_id}: {verification.get('error')}")
            return None

    if exchange_tx_id:
        verification = await gateway.verify_exchange_transfer(
            user_id=payment["user_id"],
            exchange=payment.get("exchange", ""),
            expected_amount=payment["amount"],
            expected_currency=payment["currency"],
            exchange_tx_id=exchange_tx_id,
        )
        if not verification.get("verified"):
            logger.error(f"Exchange transfer verification failed for {payment_id}")
            return None

    # Confirm the payment
    confirmed = gateway.confirm_payment(
        payment_id=payment_id,
        tx_hash=tx_hash,
        exchange_tx_id=exchange_tx_id,
    )
    if confirmed is None:
        return None

    # Activate the subscription
    if confirmed["status"] == "confirmed":
        manager = get_subscription_manager()
        sub = manager.activate_subscription(
            user_id=confirmed["user_id"],
            tier=confirmed["tier"],
            duration_days=confirmed.get("duration_days", 30),
        )
        if sub:
            logger.info(
                f"Subscription activated via crypto payment: "
                f"{confirmed['user_id']} -> {confirmed['tier']}"
            )

    return confirmed


def get_crypto_payment_status(payment_id: str) -> Optional[Dict[str, Any]]:
    """Get crypto payment status."""
    gateway = get_crypto_gateway()
    return gateway.get_payment_status(payment_id)


def get_crypto_pricing() -> List[Dict[str, Any]]:
    """Get crypto-equivalent pricing for all tiers."""
    gateway = get_crypto_gateway()
    return gateway.get_crypto_pricing()


def get_user_crypto_payments(
    user_id: str, limit: int = 50
) -> List[Dict[str, Any]]:
    """Get all crypto payments for a user."""
    gateway = get_crypto_gateway()
    return gateway.get_user_payments(user_id=user_id, limit=limit)


def get_pending_crypto_payments() -> List[Dict[str, Any]]:
    """Get all pending crypto payments (admin)."""
    gateway = get_crypto_gateway()
    return gateway.get_pending_payments()


def get_all_crypto_payments(
    limit: int = 100, offset: int = 0
) -> List[Dict[str, Any]]:
    """Get all crypto payments (admin)."""
    gateway = get_crypto_gateway()
    return gateway.get_all_payments(limit=limit, offset=offset)


def expire_stale_crypto_payments() -> int:
    """Expire stale pending payments."""
    gateway = get_crypto_gateway()
    return gateway.expire_stale_payments()


def get_crypto_gateway_status() -> Dict[str, Any]:
    """Get crypto payment gateway status."""
    gateway = get_crypto_gateway()
    return gateway.get_status()
