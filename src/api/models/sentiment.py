"""
Sentiment Models
================
Pydantic models for sentiment analysis API responses.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class SentimentSourceData(BaseModel):
    """Sentiment data from a single source for one asset."""
    score: float = Field(0.0, description="Sentiment score -1.0 to 1.0")
    volume: int = Field(0, description="Number of mentions/interactions")
    label: str = Field("neutral", description="Sentiment label")


class AssetSentiment(BaseModel):
    """Per-asset sentiment breakdown."""
    symbol: str = Field(..., description="Ticker symbol (e.g., BTC)")
    sentiment_score: float = Field(0.0, description="Aggregate sentiment score -1.0 to 1.0")
    label: str = Field("neutral", description="Sentiment classification")
    mentions_24h: int = Field(0, description="Total mentions in last 24h")
    positive_pct: float = Field(0.0, description="Percentage of positive signals")
    negative_pct: float = Field(0.0, description="Percentage of negative signals")
    trend: str = Field("neutral", description="Sentiment trend direction")
    sources: Dict[str, SentimentSourceData] = Field(default_factory=dict)


class SentimentSummaryResponse(BaseModel):
    """Response model for /api/v1/sentiment/summary."""
    fear_greed_index: Optional[int] = Field(None, description="Fear & Greed Index 0-100")
    fear_greed_label: Optional[str] = Field(None, description="Fear & Greed classification")
    overall_sentiment: float = Field(0.0, description="Overall market sentiment -1.0 to 1.0")
    overall_label: str = Field("neutral", description="Overall sentiment label")
    total_mentions_24h: int = Field(0, description="Total mentions across all assets")
    positive_pct: float = Field(0.0, description="Overall positive signal percentage")
    negative_pct: float = Field(0.0, description="Overall negative signal percentage")
    sources: Dict[str, Any] = Field(default_factory=dict, description="Per-source breakdown")
    assets: List[AssetSentiment] = Field(default_factory=list, description="Per-asset sentiment")
    updated_at: str = Field("", description="ISO timestamp of last update")
