"""
Alert Service
=============
Wraps AlertManager for API consumption.
"""

import logging
from typing import Any, Dict, List, Optional

from api.models.alerts import AlertItem, AlertSummaryResponse, AlertsResponse

logger = logging.getLogger(__name__)


def _alert_to_item(alert_dict: Dict[str, Any]) -> AlertItem:
    """Convert an alert dict to AlertItem model."""
    return AlertItem(
        alert_id=alert_dict.get("alert_id", ""),
        title=alert_dict.get("title", ""),
        message=alert_dict.get("message", ""),
        severity=alert_dict.get("severity", "info"),
        source=alert_dict.get("source", "system"),
        component=alert_dict.get("component", ""),
        details=alert_dict.get("details", {}),
        timestamp=alert_dict.get("timestamp", 0),
    )


def get_recent_alerts(
    alert_manager: Any,
    limit: int = 50,
    severity: Optional[str] = None,
) -> AlertsResponse:
    """
    Get recent alerts.

    Args:
        alert_manager: AlertManager instance
        limit: Maximum number of alerts
        severity: Optional severity filter

    Returns:
        AlertsResponse model
    """
    from monitoring.alert_manager import AlertSeverity

    severity_enum = None
    if severity:
        try:
            severity_enum = AlertSeverity(severity)
        except ValueError:
            pass

    alerts = alert_manager.get_recent_alerts(limit=limit, severity=severity_enum)
    items = [_alert_to_item(a) for a in alerts]

    return AlertsResponse(
        alerts=items,
        total_count=len(items),
    )


def get_alerts_by_source(
    alert_manager: Any,
    source: str,
    limit: int = 20,
) -> AlertsResponse:
    """
    Get alerts from a specific source.

    Args:
        alert_manager: AlertManager instance
        source: Source name to filter by
        limit: Maximum number of alerts

    Returns:
        AlertsResponse model
    """
    alerts = alert_manager.get_alerts_by_source(source=source, limit=limit)
    items = [_alert_to_item(a) for a in alerts]

    return AlertsResponse(
        alerts=items,
        total_count=len(items),
    )


def get_alert_summary(alert_manager: Any) -> AlertSummaryResponse:
    """
    Get alert summary statistics.

    Args:
        alert_manager: AlertManager instance

    Returns:
        AlertSummaryResponse model
    """
    summary = alert_manager.get_summary()

    recent_alert = None
    if summary.get("recent_alert"):
        recent_alert = _alert_to_item(summary["recent_alert"])

    return AlertSummaryResponse(
        enabled=summary.get("enabled", True),
        total_alerts=summary.get("total_alerts", 0),
        severity_breakdown=summary.get("severity_breakdown", {}),
        source_breakdown=summary.get("source_breakdown", {}),
        active_channels=summary.get("active_channels", []),
        cooldown_minutes=summary.get("cooldown_minutes", 15),
        recent_alert=recent_alert,
    )
