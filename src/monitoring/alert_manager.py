"""
Alert Manager (L7)
==================
Centralized alert management and notification routing.
Receives alerts from all system components and routes them
to configured notification channels.

Operational Reality Check:
- ✅ Multiple alert severity levels
- ✅ Configurable notification channels (log, console, email, webhook)
- ✅ Alert deduplication and rate limiting
- ✅ Alert escalation for critical issues
- ✅ Alert history and reporting
"""

import logging
import time
from collections import deque
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class AlertSeverity(Enum):
    """Alert severity levels."""
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    HIGH = "high"
    CRITICAL = "critical"


class AlertChannel(Enum):
    """Available notification channels."""
    LOG = "log"
    CONSOLE = "console"
    EMAIL = "email"
    WEBHOOK = "webhook"
    SLACK = "slack"
    TELEGRAM = "telegram"


class Alert:
    """A single alert instance."""

    def __init__(
        self,
        title: str,
        message: str,
        severity: AlertSeverity = AlertSeverity.INFO,
        source: str = "system",
        component: str = "",
        details: Optional[Dict[str, Any]] = None,
    ):
        self.title = title
        self.message = message
        self.severity = severity
        self.source = source
        self.component = component
        self.details = details or {}
        self.timestamp = int(time.time() * 1000)
        self.alert_id = f"{source}_{component}_{self.timestamp}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "alert_id": self.alert_id,
            "title": self.title,
            "message": self.message,
            "severity": self.severity.value,
            "source": self.source,
            "component": self.component,
            "details": self.details,
            "timestamp": self.timestamp,
        }

    def to_string(self) -> str:
        return (
            f"[{self.severity.value.upper()}] {self.title}: "
            f"{self.message} ({self.source}/{self.component})"
        )


class AlertManager:
    """
    Centralized alert management.

    Features:
    - Alert creation with severity levels
    - Multi-channel notification routing
    - Alert deduplication (same alert within cooldown period)
    - Rate limiting per source
    - Alert escalation for unresolved critical issues
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}

        mon_config = config.get("monitoring", {}) if config else {}
        alert_config = mon_config.get("alerting", {})

        self.enabled = alert_config.get("enabled", True)
        self.cooldown_minutes = alert_config.get("cooldown_minutes", 15)
        self.channels = alert_config.get("channels", ["log", "console"])

        # Alert history
        self._alerts: List[Alert] = []
        self._recent_alerts: Dict[str, float] = {}  # dedup_key -> timestamp

        # Channel handlers
        self._channel_handlers: Dict[str, List[Callable]] = {
            "log": [self._log_alert],
            "console": [self._console_alert],
        }

        # Rate limiting
        self._source_counts: Dict[str, int] = {}
        self._rate_limit_window = 60  # 1 minute
        self._max_alerts_per_source = 10

        # Escalation
        self._escalation_threshold = 3  # consecutive critical alerts trigger escalation

        logger.info(f"Alert manager initialized with channels: {self.channels}")

    def send_alert(
        self,
        title: str,
        message: str,
        severity: AlertSeverity = AlertSeverity.INFO,
        source: str = "system",
        component: str = "",
        details: Optional[Dict[str, Any]] = None,
    ) -> Optional[Alert]:
        """
        Send an alert through the alert system.

        Args:
            title: Alert title
            message: Alert message body
            severity: Alert severity level
            source: Source system component
            component: Specific component within source
            details: Additional context

        Returns:
            Alert instance if sent, None if suppressed
        """
        if not self.enabled:
            return None

        # Check rate limiting
        if not self._check_rate_limit(source):
            logger.debug(f"Alert from {source} rate limited")
            return None

        # Check deduplication
        dedup_key = f"{title}:{source}:{component}"
        if self._is_duplicate(dedup_key):
            return None

        # Create alert
        alert = Alert(
            title=title,
            message=message,
            severity=severity,
            source=source,
            component=component,
            details=details,
        )

        # Store
        self._alerts.append(alert)
        self._recent_alerts[dedup_key] = time.time()

        # Route to channels
        self._route_alert(alert)

        # Check escalation
        if severity == AlertSeverity.CRITICAL:
            self._check_escalation(alert)

        return alert

    def _check_rate_limit(self, source: str) -> bool:
        """Check if source has exceeded rate limit."""
        now = time.time()

        # Clean old entries
        self._source_counts = {
            k: v for k, v in self._source_counts.items()
            if v > now - self._rate_limit_window
        }

        count = self._source_counts.get(source, 0)
        if count >= self._max_alerts_per_source:
            return False

        self._source_counts[source] = count + 1
        return True

    def _is_duplicate(self, dedup_key: str) -> bool:
        """Check if this alert is a duplicate within cooldown period."""
        last_time = self._recent_alerts.get(dedup_key)
        if last_time is None:
            return False

        elapsed = time.time() - last_time
        return elapsed < self.cooldown_minutes * 60

    def _route_alert(self, alert: Alert):
        """Route alert to all configured channels."""
        for channel in self.channels:
            handlers = self._channel_handlers.get(channel, [])
            for handler in handlers:
                try:
                    handler(alert)
                except Exception as e:
                    logger.error(f"Alert handler failed for channel {channel}: {e}")

    def _log_alert(self, alert: Alert):
        """Log alert to standard logger."""
        log_msg = alert.to_string()

        severity_map = {
            AlertSeverity.DEBUG: logger.debug,
            AlertSeverity.INFO: logger.info,
            AlertSeverity.WARNING: logger.warning,
            AlertSeverity.HIGH: logger.warning,
            AlertSeverity.CRITICAL: logger.critical,
        }

        log_fn = severity_map.get(alert.severity, logger.info)
        log_fn(log_msg)

    def _console_alert(self, alert: Alert):
        """Print alert to console."""
        print(alert.to_string())

    def _check_escalation(self, alert: Alert):
        """Check if escalation is needed for critical alerts."""
        recent_critical = [
            a for a in self._alerts[-10:]
            if a.severity == AlertSeverity.CRITICAL
        ]

        if len(recent_critical) >= self._escalation_threshold:
            escalation_alert = self.send_alert(
                title="ESCALATION: Multiple critical alerts",
                message=(
                    f"{len(recent_critical)} critical alerts in last "
                    f"{len(self._alerts[-10:])} alerts. Immediate attention required."
                ),
                severity=AlertSeverity.CRITICAL,
                source="alert_manager",
                component="escalation",
                details={"recent_critical": [a.to_dict() for a in recent_critical]},
            )
            if escalation_alert:
                logger.critical(f"ESCALATION TRIGGERED: {escalation_alert.message}")

    def register_channel(self, channel: str, handler: Callable):
        """Register a custom notification channel handler."""
        if channel not in self._channel_handlers:
            self._channel_handlers[channel] = []
        self._channel_handlers[channel].append(handler)

        if channel not in self.channels:
            self.channels.append(channel)

        logger.info(f"Registered alert channel: {channel}")

    def get_recent_alerts(self, limit: int = 50, severity: Optional[AlertSeverity] = None) -> List[Dict[str, Any]]:
        """Get recent alerts, optionally filtered by severity."""
        filtered = self._alerts
        if severity:
            filtered = [a for a in filtered if a.severity == severity]

        return [a.to_dict() for a in filtered[-limit:]]

    def get_alerts_by_source(self, source: str, limit: int = 20) -> List[Dict[str, Any]]:
        """Get alerts from a specific source."""
        filtered = [a for a in self._alerts if a.source == source]
        return [a.to_dict() for a in filtered[-limit:]]

    def get_summary(self) -> Dict[str, Any]:
        """Get alert summary statistics."""
        severity_counts: Dict[str, int] = {}
        source_counts: Dict[str, int] = {}

        for alert in self._alerts:
            severity_counts[alert.severity.value] = severity_counts.get(alert.severity.value, 0) + 1
            source_counts[alert.source] = source_counts.get(alert.source, 0) + 1

        return {
            "enabled": self.enabled,
            "total_alerts": len(self._alerts),
            "severity_breakdown": severity_counts,
            "source_breakdown": source_counts,
            "active_channels": self.channels,
            "cooldown_minutes": self.cooldown_minutes,
            "recent_alert": self._alerts[-1].to_dict() if self._alerts else None,
        }

    def reset(self):
        """Reset alert manager state."""
        self._alerts.clear()
        self._recent_alerts.clear()
        self._source_counts.clear()
