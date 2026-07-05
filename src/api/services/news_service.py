"""
News Intelligence Service
=========================
Business logic layer connecting the news intelligence engine to the API.
"""

import logging
from typing import Any, Dict, List, Optional

from copilot.news_intelligence import NewsIntelligence

logger = logging.getLogger(__name__)

# Singleton instance
_news_intelligence: Optional[NewsIntelligence] = None


def get_news_intelligence() -> NewsIntelligence:
    """Get or create the news intelligence singleton."""
    global _news_intelligence
    if _news_intelligence is None:
        _news_intelligence = NewsIntelligence()
    return _news_intelligence


def get_headlines(
    symbol: Optional[str] = None,
    limit: int = 10,
    min_relevance: float = 0.0,
) -> List[Dict[str, Any]]:
    """
    Get recent news headlines.

    Args:
        symbol: Optional symbol filter
        limit: Maximum number of items
        min_relevance: Minimum relevance score

    Returns:
        List of news item dicts
    """
    engine = get_news_intelligence()
    items = engine.get_headlines(
        symbol=symbol,
        limit=limit,
        min_relevance=min_relevance,
    )
    return [item.to_dict() for item in items]


def get_impact(
    symbol: Optional[str] = None,
    limit: int = 10,
) -> List[Dict[str, Any]]:
    """
    Get market impact scores for recent news.

    Args:
        symbol: Optional symbol filter
        limit: Maximum number of items

    Returns:
        List of market impact score dicts
    """
    engine = get_news_intelligence()
    scores = engine.get_impact(symbol=symbol, limit=limit)
    return [score.to_dict() for score in scores]


def get_aggregate_sentiment(
    symbol: Optional[str] = None,
    hours: int = 24,
) -> Dict[str, Any]:
    """
    Get aggregate news sentiment.

    Args:
        symbol: Optional symbol filter
        hours: Lookback period in hours

    Returns:
        Dict with aggregate sentiment metrics
    """
    engine = get_news_intelligence()
    return engine.get_aggregate_sentiment(symbol=symbol, hours=hours)


def get_news_status() -> Dict[str, Any]:
    """Get the status of the news intelligence engine."""
    engine = get_news_intelligence()
    return engine.get_status()
