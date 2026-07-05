"""
Webhook Service
===============
Business logic layer connecting the webhook engine to the API.
"""

import logging
from typing import Any, Dict, List, Optional

from copilot.webhook_engine import WebhookEngine, WebhookEventType, WebhookStatus

logger = logging.getLogger(__name__)

# Singleton instance
_webhook_engine: Optional[WebhookEngine] = None


def get_webhook_engine() -> WebhookEngine:
    """Get or create the webhook engine singleton."""
    global _webhook_engine
    if _webhook_engine is None:
        _webhook_engine = WebhookEngine()
    return _webhook_engine


def register_endpoint(
    url: str,
    secret: str,
    event_types: List[str],
    description: str = "",
) -> Dict[str, Any]:
    """
    Register a new webhook endpoint.

    Args:
        url: Webhook URL
        secret: HMAC signing secret
        event_types: List of event type strings
        description: Optional description

    Returns:
        The registered endpoint as dict
    """
    engine = get_webhook_engine()

    # Convert string event types to enums
    type_enums = []
    for et in event_types:
        try:
            type_enums.append(WebhookEventType(et))
        except ValueError:
            logger.warning(f"Unknown event type: {et}")

    endpoint = engine.register_endpoint(
        url=url,
        secret=secret,
        event_types=type_enums,
        description=description,
    )
    return endpoint.to_dict()


def unregister_endpoint(url: str) -> bool:
    """Unregister a webhook endpoint."""
    engine = get_webhook_engine()
    return engine.unregister_endpoint(url)


def update_endpoint(
    url: str,
    is_active: Optional[bool] = None,
    retry_count: Optional[int] = None,
    timeout_seconds: Optional[int] = None,
    description: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Update a webhook endpoint's configuration.

    Args:
        url: Webhook URL to update
        is_active: Whether the endpoint is active
        retry_count: Number of retry attempts
        timeout_seconds: HTTP request timeout
        description: Endpoint description

    Returns:
        Updated endpoint as dict, or None if not found
    """
    engine = get_webhook_engine()
    for ep in engine._endpoints:
        if ep.url == url:
            if is_active is not None:
                ep.is_active = is_active
            if retry_count is not None:
                ep.retry_count = retry_count
            if timeout_seconds is not None:
                ep.timeout_seconds = timeout_seconds
            if description is not None:
                ep.description = description
            logger.info(f"Webhook endpoint updated: {url}")
            return ep.to_dict()
    return None


def get_delivery_history(
    limit: int = 50,
    event_type: Optional[str] = None,
    status: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Get webhook delivery history."""
    engine = get_webhook_engine()

    type_enum = None
    if event_type:
        try:
            type_enum = WebhookEventType(event_type)
        except ValueError:
            pass

    status_enum = None
    if status:
        try:
            status_enum = WebhookStatus(status)
        except ValueError:
            pass

    deliveries = engine.get_delivery_history(
        limit=limit,
        event_type=type_enum,
        status=status_enum,
    )
    return [d.to_dict() for d in deliveries]


def get_webhook_status() -> Dict[str, Any]:
    """Get the status of the webhook engine."""
    engine = get_webhook_engine()
    return engine.get_status()
