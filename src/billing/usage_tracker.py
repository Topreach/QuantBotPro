"""
Usage Tracker
=============
API usage tracking and rate limiting system. Monitors per-user
API call volumes, signal generation, and data access against
subscription tier limits.
"""

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class UsageMetric(Enum):
    """Types of usage metrics tracked."""

    API_CALL = "api_call"
    SIGNAL_GENERATED = "signal_generated"
    WHALE_ALERT_VIEWED = "whale_alert_viewed"
    NEWS_ITEM_VIEWED = "news_item_viewed"
    DATA_QUERY = "data_query"
    WEBHOOK_DELIVERY = "webhook_delivery"


@dataclass
class UsageRecord:
    """A single usage record."""

    user_id: str
    metric: UsageMetric
    timestamp: datetime
    value: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "user_id": self.user_id,
            "metric": self.metric.value,
            "timestamp": self.timestamp.isoformat(),
            "value": self.value,
            "metadata": self.metadata,
        }


class UsageTracker:
    """
    API usage tracking and rate limiting system.

    Tracks per-user usage across multiple metrics and enforces
    tier-based limits. Provides usage summaries and alerts
    when approaching limits.
    """

    def __init__(self):
        self._records: List[UsageRecord] = []
        self._max_records = 100000
        logger.info("UsageTracker initialized")

    def track(
        self,
        user_id: str,
        metric: UsageMetric,
        value: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> UsageRecord:
        """
        Track a usage event.

        Args:
            user_id: User performing the action
            metric: Type of usage metric
            value: Usage value (default 1)
            metadata: Optional metadata

        Returns:
            The created UsageRecord
        """
        record = UsageRecord(
            user_id=user_id,
            metric=metric,
            timestamp=datetime.utcnow(),
            value=value,
            metadata=metadata or {},
        )
        self._records.append(record)
        self._trim_records()
        return record

    def get_usage(
        self,
        user_id: str,
        metric: Optional[UsageMetric] = None,
        hours: int = 24,
    ) -> float:
        """
        Get total usage for a user in a time window.

        Args:
            user_id: User to query
            metric: Optional metric filter
            hours: Lookback window in hours

        Returns:
            Total usage count
        """
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        total = 0.0

        for record in self._records:
            if record.user_id != user_id:
                continue
            if record.timestamp < cutoff:
                continue
            if metric and record.metric != metric:
                continue
            total += record.value

        return total

    def get_usage_by_metric(
        self,
        user_id: str,
        hours: int = 24,
    ) -> Dict[str, float]:
        """
        Get usage breakdown by metric for a user.

        Args:
            user_id: User to query
            hours: Lookback window in hours

        Returns:
            Dict mapping metric names to usage counts
        """
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        usage: Dict[str, float] = defaultdict(float)

        for record in self._records:
            if record.user_id != user_id:
                continue
            if record.timestamp < cutoff:
                continue
            usage[record.metric.value] += record.value

        return dict(usage)

    def check_rate_limit(
        self,
        user_id: str,
        metric: UsageMetric,
        limit: float,
        window_minutes: int = 1,
    ) -> bool:
        """
        Check if a user has exceeded their rate limit.

        Args:
            user_id: User to check
            metric: Metric to check
            limit: Maximum allowed in the window
            window_minutes: Time window in minutes

        Returns:
            True if under limit, False if exceeded
        """
        current = self.get_usage(
            user_id=user_id,
            metric=metric,
            hours=window_minutes / 60,
        )
        return current < limit

    def get_usage_summary(
        self,
        user_id: str,
        hours: int = 24,
    ) -> Dict[str, Any]:
        """
        Get a comprehensive usage summary for a user.

        Args:
            user_id: User to query
            hours: Lookback window in hours

        Returns:
            Dict with usage summary
        """
        usage = self.get_usage_by_metric(user_id=user_id, hours=hours)
        total = sum(usage.values())

        # Peak usage hour
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        hourly_usage: Dict[int, float] = defaultdict(float)

        for record in self._records:
            if record.user_id != user_id:
                continue
            if record.timestamp < cutoff:
                continue
            hour_key = record.timestamp.hour
            hourly_usage[hour_key] += record.value

        peak_hour = max(hourly_usage, key=hourly_usage.get) if hourly_usage else None

        return {
            "user_id": user_id,
            "period_hours": hours,
            "total_usage": total,
            "by_metric": usage,
            "peak_hour": peak_hour,
            "peak_usage": hourly_usage.get(peak_hour, 0) if peak_hour else 0,
        }

    def get_status(self) -> Dict[str, Any]:
        """Get usage tracker status."""
        now = datetime.utcnow()
        recent = sum(
            1
            for r in self._records
            if (now - r.timestamp).total_seconds() < 3600
        )
        return {
            "total_records": len(self._records),
            "recent_requests_1h": recent,
            "unique_users": len(
                set(r.user_id for r in self._records)
            ),
        }

    def reset(self) -> None:
        """Reset all usage records."""
        self._records.clear()
        logger.info("UsageTracker reset")

    def _trim_records(self) -> None:
        """Trim records to max_records."""
        while len(self._records) > self._max_records:
            self._records.pop(0)
