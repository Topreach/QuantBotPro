"""
Webhook Routes
==============
REST API endpoints for managing webhook endpoints.
Provides registration, unregistration, and delivery history.
"""

import logging
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from api.middleware import UnauthorizedException, get_current_user
from api.models.webhooks import (
    WebhookDeliveryResponse,
    WebhookEndpointRequest,
    WebhookEndpointResponse,
    WebhookEndpointUpdateRequest,
    WebhookStatusResponse,
)
from api.services.webhook_service import (
    get_delivery_history,
    get_webhook_engine,
    get_webhook_status,
    register_endpoint,
    unregister_endpoint,
    update_endpoint,
)

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/endpoints", response_model=WebhookEndpointResponse)
async def create_webhook(
    request: Request,
    body: WebhookEndpointRequest,
    user: Dict[str, Any] = Depends(get_current_user),
):
    """
    Register a new webhook endpoint.

    The endpoint will receive POST requests with HMAC-SHA256 signed
    payloads for the subscribed event types.
    """
    engine = get_webhook_engine()
    endpoint = engine.register_endpoint(
        url=body.url,
        secret=body.secret,
        event_types=body.event_types,
        description=body.description or "",
    )
    return WebhookEndpointResponse(
        url=endpoint.url,
        event_types=[e.value for e in endpoint.event_types],
        description=endpoint.description,
        is_active=endpoint.is_active,
        retry_count=endpoint.retry_count,
        timeout_seconds=endpoint.timeout_seconds,
        created_at=endpoint.created_at,
    )


@router.put("/endpoints/{url:path}", response_model=WebhookEndpointResponse)
async def update_webhook(
    request: Request,
    url: str,
    body: WebhookEndpointUpdateRequest,
    user: Dict[str, Any] = Depends(get_current_user),
):
    """Update a webhook endpoint's configuration."""
    result = update_endpoint(
        url=url,
        is_active=body.is_active,
        retry_count=body.retry_count,
        timeout_seconds=body.timeout_seconds,
        description=body.description,
    )
    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"Webhook endpoint not found: {url}",
        )
    return WebhookEndpointResponse(**result)


@router.delete("/endpoints/{url:path}")
async def delete_webhook(
    request: Request,
    url: str,
    user: Dict[str, Any] = Depends(get_current_user),
):
    """Unregister a webhook endpoint."""
    engine = get_webhook_engine()
    success = engine.unregister_endpoint(url)
    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"Webhook endpoint not found: {url}",
        )
    return {"message": f"Webhook endpoint removed: {url}"}


@router.get("/endpoints", response_model=list[WebhookEndpointResponse])
async def list_webhooks(request: Request, user: Dict[str, Any] = Depends(get_current_user)):
    """List all registered webhook endpoints."""
    engine = get_webhook_engine()
    endpoints = engine.get_endpoints()
    return [
        WebhookEndpointResponse(
            url=ep.url,
            event_types=[e.value for e in ep.event_types],
            description=ep.description,
            is_active=ep.is_active,
            retry_count=ep.retry_count,
            timeout_seconds=ep.timeout_seconds,
            created_at=ep.created_at,
        )
        for ep in endpoints
    ]


@router.get("/deliveries", response_model=list[WebhookDeliveryResponse])
async def webhook_deliveries(
    request: Request,
    limit: int = Query(50, ge=1, le=500),
    event_type: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    user: Dict[str, Any] = Depends(get_current_user),
):
    """Get webhook delivery history."""
    engine = get_webhook_engine()
    deliveries = engine.get_delivery_history(
        limit=limit,
        event_type=event_type,
        status=status,
    )
    return [
        WebhookDeliveryResponse(
            endpoint_url=d.endpoint_url,
            event_type=d.event_type.value,
            status=d.status.value,
            status_code=d.status_code,
            error_message=d.error_message,
            attempt=d.attempt,
            timestamp=d.timestamp,
        )
        for d in deliveries
    ]


@router.get("/status", response_model=WebhookStatusResponse)
async def webhook_status(request: Request, user: Dict[str, Any] = Depends(get_current_user)):
    """Get the status of the Webhook Engine."""
    status = get_webhook_status()
    return WebhookStatusResponse(**status)
