"""
News Intelligence Routes
========================
REST API endpoints for the News Intelligence Engine.
Provides news headlines, market impact scores, and aggregate sentiment.
"""

import logging
from typing import Optional

from fastapi import APIRouter, Path, Query, Request

from api.models.news import (
    AggregateSentimentResponse,
    MarketImpactResponse,
    NewsItemResponse,
    NewsStatusResponse,
)
from api.services.news_service import (
    get_aggregate_sentiment,
    get_headlines,
    get_impact,
    get_news_status,
)

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/headlines", response_model=list[NewsItemResponse])
async def news_headlines(
    request: Request,
    symbol: Optional[str] = Query(None, description="Filter by symbol"),
    limit: int = Query(10, ge=1, le=100, description="Max items"),
    min_relevance: float = Query(0.0, ge=0, le=1, description="Min relevance"),
):
    """
    Get recent news headlines.

    Supports filtering by symbol and minimum relevance score.
    Results sorted by published date descending.
    """
    items = get_headlines(
        symbol=symbol,
        limit=limit,
        min_relevance=min_relevance,
    )
    return [NewsItemResponse(**item) for item in items]


@router.get("/impact", response_model=list[MarketImpactResponse])
async def news_impact(
    request: Request,
    symbol: Optional[str] = Query(None, description="Filter by symbol"),
    limit: int = Query(10, ge=1, le=100, description="Max items"),
):
    """
    Get market impact scores for recent news.

    Results sorted by absolute impact descending.
    """
    scores = get_impact(symbol=symbol, limit=limit)
    return [MarketImpactResponse(**score) for score in scores]


@router.get("/sentiment", response_model=AggregateSentimentResponse)
async def news_sentiment(
    request: Request,
    symbol: Optional[str] = Query(None, description="Filter by symbol"),
    hours: int = Query(24, ge=1, le=168, description="Lookback hours"),
):
    """
    Get aggregate news sentiment.

    Returns average sentiment, distribution, and top impact item
    for the specified lookback period.
    """
    sentiment = get_aggregate_sentiment(symbol=symbol, hours=hours)
    return AggregateSentimentResponse(**sentiment)


@router.get("/status", response_model=NewsStatusResponse)
async def news_status(request: Request):
    """Get the status of the News Intelligence engine."""
    status = get_news_status()
    return NewsStatusResponse(**status)
