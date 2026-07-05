"""
Sentiment Routes
================
REST API endpoints for social sentiment data.
Provides real-time sentiment analysis for the Sentiment dashboard tab.
"""

import logging
from typing import Any, Dict

from fastapi import APIRouter, Request

from api.models.sentiment import SentimentSummaryResponse
from api.services.sentiment_service import SentimentService

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_sentiment_service(request: Request) -> SentimentService:
    """Get or create the sentiment service from app state."""
    app = request.app
    if not hasattr(app.state, "sentiment_service") or app.state.sentiment_service is None:
        from alternative_data.social_sentiment import SocialSentimentCollector
        collector = getattr(app.state, "sentiment_collector", None)
        if collector is None:
            collector = SocialSentimentCollector()
            app.state.sentiment_collector = collector
        app.state.sentiment_service = SentimentService(collector)
    return app.state.sentiment_service


@router.get("/summary", response_model=SentimentSummaryResponse)
async def get_sentiment_summary(request: Request):
    """
    Get a comprehensive sentiment summary for the dashboard.

    Returns:
        - fear_greed_index: Crypto Fear & Greed Index (0-100)
        - overall_sentiment: Aggregate sentiment score (-1.0 to 1.0)
        - total_mentions_24h: Total social media mentions
        - positive_pct / negative_pct: Sentiment breakdown
        - assets: Per-asset sentiment data
        - sources: Per-source breakdown (fear_greed, reddit, news)
    """
    service = _get_sentiment_service(request)
    return await service.get_summary()


@router.get("/status")
async def get_sentiment_status(request: Request):
    """Get the sentiment collector status."""
    collector = getattr(request.app.state, "sentiment_collector", None)
    if collector is None:
        return {"status": "not_initialized"}
    return collector.get_status()


@router.get("/trending")
async def get_trending_symbols(request: Request):
    """Get the most mentioned symbols by volume."""
    collector = getattr(request.app.state, "sentiment_collector", None)
    if collector is None:
        return []
    return collector.get_trending_symbols(top_n=5)


@router.get("/analysis")
async def get_sentiment_analysis(request: Request):
    """
    Get OpenAI-powered sentiment analysis for predictions.
    Returns structured analysis including market mood, key drivers,
    and per-asset sentiment adjustments.
    """
    service = _get_sentiment_service(request)
    app = request.app

    # Get OpenAI client if available
    openai_client = None
    openai_model = "gpt-4o-mini"
    try:
        if hasattr(app.state, "openai_api_key") and app.state.openai_api_key:
            from openai import OpenAI
            openai_client = OpenAI(api_key=app.state.openai_api_key)
            openai_model = getattr(app.state, "openai_model", "gpt-4o-mini")
    except Exception as e:
        logger.warning(f"Failed to initialize OpenAI client: {e}")

    analysis = await service.get_openai_sentiment_analysis(openai_client, openai_model)
    return analysis
