"""
News Intelligence Models
========================
Pydantic models for the News Intelligence Engine API.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class NewsItemResponse(BaseModel):
    """A single news item with metadata."""

    title: str
    source: str
    url: str
    published_at: datetime
    sentiment: float = Field(..., ge=-1, le=1)
    relevance_score: float = Field(..., ge=0, le=1)
    categories: List[str]
    symbols: List[str] = Field(default_factory=list)


class MarketImpactResponse(BaseModel):
    """Market impact assessment for a news item."""

    news_item: NewsItemResponse
    impact_score: float = Field(..., ge=-10, le=10)
    confidence: float = Field(..., ge=0, le=1)
    affected_symbols: List[str]
    reasoning: str


class AggregateSentimentResponse(BaseModel):
    """Aggregate news sentiment metrics."""

    symbol: str
    period_hours: int
    total_news: int
    avg_sentiment: float
    sentiment_std: float
    positive_count: int
    negative_count: int
    neutral_count: int
    top_impact: Optional[MarketImpactResponse] = None


class NewsStatusResponse(BaseModel):
    """News Intelligence engine status."""

    total_news_items: int
    total_impact_scores: int
