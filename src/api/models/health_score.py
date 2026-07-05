"""
Portfolio Health Score Models
=============================
Pydantic models for the Portfolio Health Score API.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class HealthDimensionResponse(BaseModel):
    """A single dimension of portfolio health."""

    name: str
    score: float = Field(..., ge=0, le=100)
    weight: float = Field(..., ge=0, le=1)
    details: Dict[str, Any] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)


class PortfolioHealthResponse(BaseModel):
    """Complete portfolio health assessment."""

    composite_score: float = Field(..., ge=0, le=100)
    dimensions: List[HealthDimensionResponse]
    rating: str
    top_concerns: List[str]
    recommendations: List[str]
    timestamp: datetime


class HealthScoreStatusResponse(BaseModel):
    """Health score engine status."""

    dimension_weights: Dict[str, float]
