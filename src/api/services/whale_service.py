"""
Whale Service
=============
Business logic layer connecting the whale tracker to the API.
"""

import logging
from typing import Any, Dict, List, Optional

from alternative_data.onchain_metrics import OnChainMetricsCollector
from copilot.whale_tracker import WhaleAlert, WhaleTracker

logger = logging.getLogger(__name__)


def get_whale_tracker(
    onchain_collector: Optional[OnChainMetricsCollector] = None,
) -> WhaleTracker:
    """Get or create the whale tracker singleton."""
    return WhaleTracker(onchain_collector=onchain_collector)


def get_whale_alerts(
    onchain_collector: Optional[OnChainMetricsCollector] = None,
    limit: int = 20,
    min_amount: Optional[float] = None,
    alert_type: Optional[str] = None,
) -> List[WhaleAlert]:
    """
    Get whale alerts with optional filtering.

    Args:
        onchain_collector: The on-chain metrics collector
        limit: Maximum number of alerts
        min_amount: Minimum transaction amount in USD
        alert_type: Filter by alert type

    Returns:
        List of WhaleAlert objects
    """
    tracker = get_whale_tracker(onchain_collector)
    return tracker.get_alerts(
        limit=limit,
        min_amount=min_amount,
        alert_type=alert_type,
    )


def get_whale_summary(
    onchain_collector: Optional[OnChainMetricsCollector] = None,
) -> Dict[str, Any]:
    """
    Get aggregated whale activity summary.

    Args:
        onchain_collector: The on-chain metrics collector

    Returns:
        WhaleSummary as a dictionary
    """
    tracker = get_whale_tracker(onchain_collector)
    summary = tracker.get_summary()
    return summary.to_dict()


def get_exchange_flows(
    onchain_collector: Optional[OnChainMetricsCollector] = None,
    chain: Optional[str] = None,
    days: int = 7,
) -> Dict[str, Any]:
    """
    Get exchange flow data.

    Args:
        onchain_collector: The on-chain metrics collector
        chain: Optional chain filter
        days: Lookback period

    Returns:
        Exchange flow data as dictionary
    """
    tracker = get_whale_tracker(onchain_collector)
    return tracker.get_exchange_flows(chain=chain, days=days)


def get_stablecoin_ratio(
    onchain_collector: Optional[OnChainMetricsCollector] = None,
) -> Optional[float]:
    """
    Get the stablecoin ratio.

    Args:
        onchain_collector: The on-chain metrics collector

    Returns:
        Stablecoin ratio or None
    """
    tracker = get_whale_tracker(onchain_collector)
    return tracker.get_stablecoin_ratio()


def get_whale_status(
    onchain_collector: Optional[OnChainMetricsCollector] = None,
) -> Dict[str, Any]:
    """Get the status of the whale tracker."""
    tracker = get_whale_tracker(onchain_collector)
    return tracker.get_status()
