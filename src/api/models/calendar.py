"""
Economic Calendar Models
========================
Pydantic models for the Economic Calendar API.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class EconomicEventResponse(BaseModel):
    """A scheduled economic event."""

    title: str
    category: str
    importance: str
    event_time: datetime
    country: str = "US"
    previous_value: Optional[float] = None
    expected_value: Optional[float] = None
    actual_value: Optional[float] = None
    impact_score: Optional[float] = None
    description: str = ""
    symbols_affected: List[str] = Field(default_factory=list)


class EventRiskAssessmentResponse(BaseModel):
    """Risk assessment for an upcoming economic event."""

    event: EconomicEventResponse
    risk_level: str
    portfolio_exposure_at_risk: float
    recommended_action: str
    confidence: float = Field(..., ge=0, le=1)
    reasoning: str


class EventDashboardResponse(BaseModel):
    """Complete event risk dashboard."""

    total_upcoming_events: int
    critical_events: int
    high_risk_events: int
    moderate_risk_events: int
    total_exposure_at_risk: float
    assessments: List[EventRiskAssessmentResponse]


class CalendarStatusResponse(BaseModel):
    """Economic calendar status."""

    total_events: int
    upcoming_events: int
    past_events: int
    next_event: Optional[str] = None
