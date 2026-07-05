"""
Alert Models
============
Pydantic models for alert-related endpoints.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class AlertItem(BaseModel):
    """A single alert."""
    alert_id: str = Field(..., description="Unique alert identifier")
    title: str = Field(..., description="Alert title")
    message: str = Field(..., description="Alert message")
    severity: str = Field(..., description="Alert severity (debug/info/warning/high/critical)")
    source: str = Field(..., description="Source component")
    component: str = Field(..., description="Specific component")
    details: Dict[str, Any] = Field(default_factory=dict, description="Additional details")
    timestamp: int = Field(..., description="Alert timestamp (ms)")


class AlertsResponse(BaseModel):
    """List of alerts."""
    alerts: List[AlertItem] = Field(..., description="Alert list")
    total_count: int = Field(..., description="Total number of alerts")


class AlertSummaryResponse(BaseModel):
    """Alert summary statistics."""
    enabled: bool = Field(..., description="Whether alerting is enabled")
    total_alerts: int = Field(..., description="Total alerts recorded")
    severity_breakdown: Dict[str, int] = Field(..., description="Count by severity")
    source_breakdown: Dict[str, int] = Field(..., description="Count by source")
    active_channels: List[str] = Field(..., description="Active notification channels")
    cooldown_minutes: int = Field(..., description="Alert cooldown period")
    recent_alert: Optional[AlertItem] = Field(None, description="Most recent alert")
