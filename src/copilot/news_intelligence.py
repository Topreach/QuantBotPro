"""
News Intelligence Engine
========================
News monitoring and market impact scoring system. Tracks news events
across categories (regulatory, ETF, token unlocks, exchange, macro)
and computes market impact scores with confidence levels.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class NewsItem:
    """A single news item with metadata."""

    title: str
    source: str
    url: str
    published_at: datetime
    sentiment: float  # -1 to 1
    relevance_score: float  # 0 to 1
    categories: List[str]  # regulatory, etf, token_unlock, exchange, macro
    symbols: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "source": self.source,
            "url": self.url,
            "published_at": self.published_at.isoformat(),
            "sentiment": self.sentiment,
            "relevance_score": self.relevance_score,
            "categories": self.categories,
            "symbols": self.symbols,
        }


@dataclass
class MarketImpactScore:
    """Market impact assessment for a news item."""

    news_item: NewsItem
    impact_score: float  # -10 to +10
    confidence: float  # 0 to 1
    affected_symbols: List[str]
    reasoning: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "news_item": self.news_item.to_dict(),
            "impact_score": self.impact_score,
            "confidence": self.confidence,
            "affected_symbols": self.affected_symbols,
            "reasoning": self.reasoning,
        }


# Category impact multipliers
CATEGORY_IMPACT: Dict[str, float] = {
    "regulatory": 8.0,  # Regulatory news has highest impact
    "etf": 7.0,  # ETF news is highly impactful
    "macro": 6.0,  # Macroeconomic news
    "exchange": 5.0,  # Exchange-related news
    "token_unlock": 4.0,  # Token unlock events
    "partnership": 3.0,  # Partnerships and integrations
    "technology": 2.0,  # Technology upgrades
    "general": 1.0,  # General news
}


class NewsIntelligence:
    """
    News monitoring and market impact scoring engine.

    Tracks news events, computes sentiment, and estimates
    market impact with confidence levels.
    """

    def __init__(self):
        self._news_items: List[NewsItem] = []
        self._impact_scores: List[MarketImpactScore] = []
        self._max_items = 10000
        logger.info("NewsIntelligence initialized")

    def add_news_item(self, item: NewsItem) -> MarketImpactScore:
        """
        Add a news item and compute its market impact.

        Args:
            item: The news item to process

        Returns:
            MarketImpactScore for this news item
        """
        self._news_items.append(item)

        # Compute impact score
        impact = self._compute_impact(item)

        self._impact_scores.append(impact)
        self._trim_storage()

        return impact

    def _compute_impact(self, item: NewsItem) -> MarketImpactScore:
        """Compute market impact score for a news item."""
        # Base impact from category
        max_category_impact = max(
            CATEGORY_IMPACT.get(cat, 1.0) for cat in item.categories
        )

        # Sentiment-weighted impact
        sentiment_multiplier = abs(item.sentiment)
        direction = 1 if item.sentiment >= 0 else -1

        # Relevance adjustment
        relevance_mult = item.relevance_score

        # Recency boost (news decays over 7 days)
        hours_ago = (datetime.utcnow() - item.published_at).total_seconds() / 3600
        recency_boost = max(0, 1 - hours_ago / 168)  # Decay over 7 days

        # Compute final impact
        impact = (
            max_category_impact
            * sentiment_multiplier
            * direction
            * relevance_mult
            * (0.5 + 0.5 * recency_boost)
        )

        # Clamp to [-10, 10]
        impact = float(np.clip(impact, -10, 10))

        # Confidence based on source reliability and data quality
        confidence = self._compute_confidence(item)

        # Build reasoning
        reasoning = self._build_reasoning(item, impact)

        return MarketImpactScore(
            news_item=item,
            impact_score=impact,
            confidence=confidence,
            affected_symbols=item.symbols,
            reasoning=reasoning,
        )

    def _compute_confidence(self, item: NewsItem) -> float:
        """Compute confidence in the impact assessment."""
        confidence = 0.5  # Base confidence

        # Higher confidence for more specific categories
        if "regulatory" in item.categories:
            confidence += 0.2
        if "etf" in item.categories:
            confidence += 0.15

        # Higher confidence for recent news
        hours_ago = (datetime.utcnow() - item.published_at).total_seconds() / 3600
        if hours_ago < 24:
            confidence += 0.15
        elif hours_ago < 72:
            confidence += 0.1

        # Higher confidence with strong sentiment
        if abs(item.sentiment) > 0.7:
            confidence += 0.1

        return float(min(confidence, 1.0))

    def _build_reasoning(self, item: NewsItem, impact: float) -> str:
        """Build human-readable reasoning for the impact score."""
        parts = []

        # Category reasoning
        for cat in item.categories:
            if cat in CATEGORY_IMPACT:
                if CATEGORY_IMPACT[cat] >= 6:
                    parts.append(f"High-impact {cat} news")
                elif CATEGORY_IMPACT[cat] >= 3:
                    parts.append(f"Medium-impact {cat} news")

        # Sentiment reasoning
        if item.sentiment > 0.5:
            parts.append("strongly positive sentiment")
        elif item.sentiment > 0.1:
            parts.append("positive sentiment")
        elif item.sentiment < -0.5:
            parts.append("strongly negative sentiment")
        elif item.sentiment < -0.1:
            parts.append("negative sentiment")

        # Relevance
        if item.relevance_score > 0.8:
            parts.append("highly relevant to trading universe")

        return ". ".join(parts) if parts else "General market news"

    def get_headlines(
        self,
        symbol: Optional[str] = None,
        limit: int = 10,
        min_relevance: float = 0.0,
    ) -> List[NewsItem]:
        """
        Get recent news headlines.

        Args:
            symbol: Optional symbol filter
            limit: Maximum number of items
            min_relevance: Minimum relevance score

        Returns:
            List of NewsItem objects
        """
        filtered = list(self._news_items)

        if symbol:
            filtered = [
                n for n in filtered if symbol in n.symbols
            ]

        if min_relevance > 0:
            filtered = [
                n
                for n in filtered
                if n.relevance_score >= min_relevance
            ]

        # Sort by published date descending
        filtered.sort(key=lambda n: n.published_at, reverse=True)

        return filtered[:limit]

    def get_impact(
        self,
        symbol: Optional[str] = None,
        limit: int = 10,
    ) -> List[MarketImpactScore]:
        """
        Get market impact scores for recent news.

        Args:
            symbol: Optional symbol filter
            limit: Maximum number of items

        Returns:
            List of MarketImpactScore objects
        """
        filtered = list(self._impact_scores)

        if symbol:
            filtered = [
                i
                for i in filtered
                if symbol in i.affected_symbols
            ]

        # Sort by absolute impact descending
        filtered.sort(
            key=lambda i: abs(i.impact_score), reverse=True
        )

        return filtered[:limit]

    def get_aggregate_sentiment(
        self,
        symbol: Optional[str] = None,
        hours: int = 24,
    ) -> Dict[str, Any]:
        """
        Get aggregate news sentiment for a symbol or overall.

        Args:
            symbol: Optional symbol filter
            hours: Lookback period in hours

        Returns:
            Dict with aggregate sentiment metrics
        """
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        relevant = [
            n for n in self._news_items if n.published_at >= cutoff
        ]

        if symbol:
            relevant = [
                n for n in relevant if symbol in n.symbols
            ]

        if not relevant:
            return {
                "symbol": symbol or "all",
                "period_hours": hours,
                "total_news": 0,
                "avg_sentiment": 0.0,
                "sentiment_std": 0.0,
                "positive_count": 0,
                "negative_count": 0,
                "neutral_count": 0,
                "top_impact": None,
            }

        sentiments = [n.sentiment for n in relevant]
        impacts = [
            i
            for i in self._impact_scores
            if i.news_item in relevant
        ]

        return {
            "symbol": symbol or "all",
            "period_hours": hours,
            "total_news": len(relevant),
            "avg_sentiment": float(np.mean(sentiments)),
            "sentiment_std": float(np.std(sentiments)),
            "positive_count": sum(1 for s in sentiments if s > 0.1),
            "negative_count": sum(1 for s in sentiments if s < -0.1),
            "neutral_count": sum(
                1 for s in sentiments if -0.1 <= s <= 0.1
            ),
            "top_impact": (
                max(impacts, key=lambda i: abs(i.impact_score)).to_dict()
                if impacts
                else None
            ),
        }

    def get_status(self) -> Dict[str, Any]:
        """Get engine status."""
        return {
            "total_news_items": len(self._news_items),
            "total_impact_scores": len(self._impact_scores),
        }

    def reset(self) -> None:
        """Reset all stored data."""
        self._news_items.clear()
        self._impact_scores.clear()

    def _trim_storage(self) -> None:
        """Trim storage to max_items."""
        while len(self._news_items) > self._max_items:
            self._news_items.pop(0)
        while len(self._impact_scores) > self._max_items:
            self._impact_scores.pop(0)
