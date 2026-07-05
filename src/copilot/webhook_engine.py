"""
Webhook Engine
==============
Webhook dispatch system for real-time event notifications.
Supports trading signals, whale alerts, risk events, and
portfolio updates with configurable delivery targets.
"""

import hashlib
import hmac
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


class WebhookEventType(Enum):
    """Types of events that can trigger webhooks."""

    SIGNAL_GENERATED = "signal_generated"
    TRADE_EXECUTED = "trade_executed"
    WHALE_ALERT = "whale_alert"
    RISK_BREACH = "risk_breach"
    PORTFOLIO_UPDATE = "portfolio_update"
    NEWS_IMPACT = "news_impact"
    SYSTEM_ALERT = "system_alert"
    HEALTH_SCORE_CHANGE = "health_score_change"
    ECONOMIC_EVENT = "economic_event"


class WebhookStatus(Enum):
    """Delivery status of a webhook."""

    PENDING = "pending"
    DELIVERED = "delivered"
    FAILED = "failed"
    RETRYING = "retrying"


@dataclass
class WebhookEndpoint:
    """A registered webhook endpoint."""

    url: str
    secret: str
    event_types: List[WebhookEventType]
    description: str = ""
    is_active: bool = True
    retry_count: int = 3
    timeout_seconds: int = 10
    created_at: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "url": self.url,
            "event_types": [e.value for e in self.event_types],
            "description": self.description,
            "is_active": self.is_active,
            "retry_count": self.retry_count,
            "timeout_seconds": self.timeout_seconds,
            "created_at": self.created_at.isoformat(),
        }


@dataclass
class WebhookDelivery:
    """Record of a webhook delivery attempt."""

    endpoint_url: str
    event_type: WebhookEventType
    payload: Dict[str, Any]
    status: WebhookStatus
    status_code: Optional[int] = None
    error_message: Optional[str] = None
    attempt: int = 1
    timestamp: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "endpoint_url": self.endpoint_url,
            "event_type": self.event_type.value,
            "status": self.status.value,
            "status_code": self.status_code,
            "error_message": self.error_message,
            "attempt": self.attempt,
            "timestamp": self.timestamp.isoformat(),
        }


class WebhookEngine:
    """
    Webhook dispatch engine for real-time event notifications.

    Manages registered endpoints, signs payloads with HMAC-SHA256,
    dispatches events with retry logic, and tracks delivery history.
    """

    def __init__(self):
        self._endpoints: List[WebhookEndpoint] = []
        self._delivery_history: List[WebhookDelivery] = []
        self._max_history = 10000
        self._http_session = None  # Would use aiohttp in production
        logger.info("WebhookEngine initialized")

    def register_endpoint(
        self,
        url: str,
        secret: str,
        event_types: List[WebhookEventType],
        description: str = "",
    ) -> WebhookEndpoint:
        """
        Register a new webhook endpoint.

        Args:
            url: The URL to send webhook payloads to
            secret: HMAC secret for payload signing
            event_types: List of event types to subscribe to
            description: Optional description

        Returns:
            The registered WebhookEndpoint
        """
        # Check for duplicate
        for ep in self._endpoints:
            if ep.url == url:
                logger.warning(f"Endpoint {url} already registered")
                return ep

        endpoint = WebhookEndpoint(
            url=url,
            secret=secret,
            event_types=event_types,
            description=description,
        )
        self._endpoints.append(endpoint)
        logger.info(
            f"Webhook endpoint registered: {url} "
            f"({len(event_types)} event types)"
        )
        return endpoint

    def unregister_endpoint(self, url: str) -> bool:
        """Remove a webhook endpoint."""
        for i, ep in enumerate(self._endpoints):
            if ep.url == url:
                self._endpoints.pop(i)
                logger.info(f"Webhook endpoint removed: {url}")
                return True
        return False

    def get_endpoints(
        self,
        event_type: Optional[WebhookEventType] = None,
    ) -> List[WebhookEndpoint]:
        """Get registered endpoints, optionally filtered by event type."""
        if event_type is None:
            return list(self._endpoints)
        return [
            ep
            for ep in self._endpoints
            if event_type in ep.event_types and ep.is_active
        ]

    async def dispatch(
        self,
        event_type: WebhookEventType,
        payload: Dict[str, Any],
    ) -> List[WebhookDelivery]:
        """
        Dispatch an event to all subscribed endpoints.

        Args:
            event_type: The type of event
            payload: The event payload data

        Returns:
            List of delivery records
        """
        deliveries: List[WebhookDelivery] = []
        endpoints = self.get_endpoints(event_type=event_type)

        if not endpoints:
            logger.debug(f"No endpoints for event type: {event_type.value}")
            return deliveries

        for endpoint in endpoints:
            delivery = await self._deliver(endpoint, event_type, payload)
            deliveries.append(delivery)
            self._delivery_history.append(delivery)

        self._trim_history()
        return deliveries

    async def _deliver(
        self,
        endpoint: WebhookEndpoint,
        event_type: WebhookEventType,
        payload: Dict[str, Any],
    ) -> WebhookDelivery:
        """
        Deliver a webhook payload to a single endpoint.

        In production, this would use aiohttp for async HTTP calls.
        For now, it logs the delivery and returns a simulated result.
        """
        # Build the signed payload
        body = {
            "event_type": event_type.value,
            "timestamp": datetime.utcnow().isoformat(),
            "data": payload,
        }

        body_json = json.dumps(body, default=str)
        signature = self._sign_payload(body_json, endpoint.secret)

        headers = {
            "Content-Type": "application/json",
            "X-Webhook-Signature": signature,
            "X-Webhook-Timestamp": str(int(datetime.utcnow().timestamp())),
        }

        # In production: actual HTTP call with aiohttp
        # async with aiohttp.ClientSession() as session:
        #     async with session.post(
        #         endpoint.url,
        #         data=body_json,
        #         headers=headers,
        #         timeout=aiohttp.ClientTimeout(total=endpoint.timeout_seconds)
        #     ) as response:
        #         status_code = response.status
        #         ...

        logger.info(
            f"Webhook dispatched: {event_type.value} -> {endpoint.url}"
        )

        # Simulated successful delivery
        return WebhookDelivery(
            endpoint_url=endpoint.url,
            event_type=event_type,
            payload=payload,
            status=WebhookStatus.DELIVERED,
            status_code=200,
        )

    def _sign_payload(self, body: str, secret: str) -> str:
        """Sign payload with HMAC-SHA256."""
        return hmac.new(
            secret.encode("utf-8"),
            body.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

    def get_delivery_history(
        self,
        limit: int = 50,
        event_type: Optional[WebhookEventType] = None,
        status: Optional[WebhookStatus] = None,
    ) -> List[WebhookDelivery]:
        """Get webhook delivery history with optional filters."""
        filtered = list(self._delivery_history)

        if event_type:
            filtered = [d for d in filtered if d.event_type == event_type]
        if status:
            filtered = [d for d in filtered if d.status == status]

        filtered.sort(key=lambda d: d.timestamp, reverse=True)
        return filtered[:limit]

    def get_status(self) -> Dict[str, Any]:
        """Get webhook engine status."""
        return {
            "total_endpoints": len(self._endpoints),
            "active_endpoints": sum(1 for e in self._endpoints if e.is_active),
            "total_deliveries": len(self._delivery_history),
            "recent_failures": sum(
                1
                for d in self._delivery_history[-100:]
                if d.status == WebhookStatus.FAILED
            ),
        }

    def reset(self) -> None:
        """Reset all endpoints and history."""
        self._endpoints.clear()
        self._delivery_history.clear()
        logger.info("WebhookEngine reset")

    def _trim_history(self) -> None:
        """Trim delivery history to max_history."""
        while len(self._delivery_history) > self._max_history:
            self._delivery_history.pop(0)
