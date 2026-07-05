"""
Webhook Models
==============
Pydantic models for the Webhook Engine API.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class WebhookEndpointRequest(BaseModel):
    """Request to register a webhook endpoint."""

    url: str = Field(..., min_length=1, description="Webhook URL")
    secret: str = Field(..., min_length=16, description="HMAC signing secret")
    event_types: List[str] = Field(
        ..., min_length=1, description="Subscribed event types"
    )
    description: str = ""


class WebhookEndpointUpdateRequest(BaseModel):
    """Request to update a webhook endpoint."""

    is_active: Optional[bool] = None
    retry_count: Optional[int] = Field(None, ge=1, le=10)
    timeout_seconds: Optional[int] = Field(None, ge=1, le=60)
    description: Optional[str] = None


class WebhookEndpointResponse(BaseModel):
    """A registered webhook endpoint."""

    url: str
    event_types: List[str]
    description: str = ""
    is_active: bool = True
    retry_count: int = 3
    timeout_seconds: int = 10
    created_at: datetime


class WebhookDeliveryResponse(BaseModel):
    """Record of a webhook delivery attempt."""

    endpoint_url: str
    event_type: str
    status: str
    status_code: Optional[int] = None
    error_message: Optional[str] = None
    attempt: int = 1
    timestamp: datetime


class WebhookStatusResponse(BaseModel):
    """Webhook engine status."""

    total_endpoints: int
    active_endpoints: int
    total_deliveries: int
    recent_failures: int
