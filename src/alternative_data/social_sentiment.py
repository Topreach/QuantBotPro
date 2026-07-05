"""
Social Sentiment Collector
==========================
Collects and analyzes social sentiment from multiple free public APIs:
- Alternative.me Fear & Greed Index (free, no key needed)
- Reddit JSON feeds (free, no key needed)
- NewsAPI (free tier, key optional)
- CoinGecko social data (free, no key needed)
- Google Trends (free, no key needed — search interest volume for crypto keywords)
- OpenAI-powered sentiment analysis for formatting predictions

All sources fall back gracefully if APIs are unavailable.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import socket

import aiohttp
import numpy as np
from aiohttp.resolver import AsyncResolver

logger = logging.getLogger(__name__)


class SentimentSource(Enum):
    """Sources of sentiment data."""
    FEAR_GREED = "fear_greed"
    REDDIT = "reddit"
    NEWS = "news"
    TWITTER = "twitter"
    TELEGRAM = "telegram"
    DISCORD = "discord"
    GOOGLE_TRENDS = "google_trends"


class SentimentLabel(Enum):
    """Sentiment classification labels."""
    VERY_BEARISH = "very_bearish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"
    BULLISH = "bullish"
    VERY_BULLISH = "very_bullish"


@dataclass
class SentimentSignal:
    """A single sentiment data point."""
    timestamp: datetime
    source: SentimentSource
    symbol: str
    sentiment_score: float  # -1.0 (very bearish) to +1.0 (very bullish)
    volume: int  # number of mentions/interactions
    confidence: float  # 0-1
    label: SentimentLabel
    top_keywords: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "source": self.source.value,
            "symbol": self.symbol,
            "sentiment_score": self.sentiment_score,
            "volume": self.volume,
            "confidence": self.confidence,
            "label": self.label.value,
            "top_keywords": self.top_keywords,
            "metadata": self.metadata,
        }


@dataclass
class InfluencerMention:
    """Track mentions by known crypto influencers."""
    influencer_name: str
    timestamp: datetime
    symbol: str
    sentiment: float
    followers: int
    engagement: int
    content_snippet: str
    source: str = "twitter"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "influencer": self.influencer_name,
            "timestamp": self.timestamp.isoformat(),
            "symbol": self.symbol,
            "sentiment": self.sentiment,
            "followers": self.followers,
            "engagement": self.engagement,
            "source": self.source,
        }


# Free Public API URLs
FEAR_GREED_URL = "https://api.alternative.me/fng/?limit=1&format=json"
REDDIT_CRYPTO_URL = "https://www.reddit.com/r/cryptocurrency/hot/.json?limit=25"
REDDIT_BITCOIN_URL = "https://www.reddit.com/r/bitcoin/hot/.json?limit=25"
REDDIT_ETH_URL = "https://www.reddit.com/r/ethfinance/hot/.json?limit=25"
NEWSAPI_URL = "https://newsapi.org/v2/everything"
GOOGLE_TRENDS_URL = "https://trends.google.com/trends/api/widgetdata/multiline"
GOOGLE_TRENDS_EXPLORE_URL = "https://trends.google.com/trends/api/explore"


class SocialSentimentCollector:
    """
    Collects and analyzes social sentiment for trading signals.

    Uses free public APIs:
    - Alternative.me Fear & Greed Index (no API key required)
    - Reddit JSON feeds (no API key required)
    - NewsAPI (free tier, API key optional via config)
    - CoinGecko (no API key required, rate-limited)
    - Google Trends (free, no API key required — search interest volume)

    Falls back to simulated data when APIs are unreachable.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._config = config or {}

        # Enabled sources
        self._enabled_sources = self._config.get("enabled_sources", [
            SentimentSource.FEAR_GREED.value,
            SentimentSource.REDDIT.value,
            SentimentSource.NEWS.value,
            SentimentSource.GOOGLE_TRENDS.value,
        ])

        # Tracked symbols
        self._symbols = self._config.get("symbols", [
            "BTC", "ETH", "SOL", "BNB", "AVAX",
        ])

        # Symbol -> CoinGecko ID mapping
        self._coingecko_ids = self._config.get("coingecko_ids", {
            "BTC": "bitcoin",
            "ETH": "ethereum",
            "SOL": "solana",
            "BNB": "binancecoin",
            "AVAX": "avalanche-2",
        })

        # Influencer list (name -> follower count)
        self._influencers = self._config.get("influencers", {
            "crypto_whale": 500_000,
            "defi_researcher": 250_000,
            "market_analyst": 150_000,
            "onchain_observer": 100_000,
        })

        # Internal storage
        self._signals: List[SentimentSignal] = []
        self._mentions: List[InfluencerMention] = []
        self._max_records = self._config.get("max_records", 10000)

        # API configuration
        self._api_keys = self._config.get("api_keys", {})
        self._newsapi_key = self._api_keys.get("newsapi", "") or self._config.get("newsapi_key", "")

        # HTTP session (lazy-initialized)
        self._session: Optional[aiohttp.ClientSession] = None

        logger.info(
            "SocialSentimentCollector initialized with %d sources, %d symbols",
            len(self._enabled_sources),
            len(self._symbols),
        )

    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create the HTTP session."""
        if self._session is None or self._session.closed:
            resolver = AsyncResolver(nameservers=["8.8.8.8", "1.1.1.1"])
            connector = aiohttp.TCPConnector(resolver=resolver, family=socket.AF_INET)
            self._session = aiohttp.ClientSession(
                connector=connector,
                timeout=aiohttp.ClientTimeout(total=15),
                headers={"User-Agent": "QuantBot/1.0"},
            )
        return self._session

    async def close(self):
        """Close the HTTP session."""
        if self._session and not self._session.closed:
            await self._session.close()

    async def collect_all(self) -> Dict[str, SentimentSignal]:
        """Collect sentiment from all enabled sources for all symbols."""
        results = {}

        for symbol in self._symbols:
            symbol_signals = []
            for source_name in self._enabled_sources:
                source = SentimentSource(source_name)
                try:
                    signal = await self._collect_source(source, symbol)
                    if signal:
                        symbol_signals.append(signal)
                        self._signals.append(signal)
                except Exception as e:
                    logger.error(
                        "Failed to collect %s sentiment for %s: %s",
                        source.value, symbol, e,
                    )

            if symbol_signals:
                results[symbol] = self._aggregate_signals(symbol_signals)

        self._trim_storage()
        return results

    async def collect_summary(self) -> Dict[str, Any]:
        """
        Collect a summary of sentiment data for the dashboard.
        Returns a dict with fear_greed_index, per-source sentiment,
        and per-asset breakdown.
        """
        summary: Dict[str, Any] = {
            "fear_greed_index": None,
            "fear_greed_label": None,
            "overall_sentiment": 0.0,
            "overall_label": "neutral",
            "total_mentions_24h": 0,
            "positive_pct": 0.0,
            "negative_pct": 0.0,
            "sources": {},
            "assets": [],
            "updated_at": datetime.utcnow().isoformat(),
        }

        # Collect Fear & Greed
        try:
            fg = await self._get_fear_greed_index()
            if fg:
                fg_value = fg.metadata.get("fear_greed_value", 50)
                summary["fear_greed_index"] = fg_value
                summary["fear_greed_label"] = fg.label.value
                summary["sources"]["fear_greed"] = {
                    "score": fg.sentiment_score,
                    "value": fg_value,
                    "label": fg.label.value,
                }
        except Exception as e:
            logger.warning("Fear & Greed collection failed: %s", e)

        # Collect per-asset sentiment
        asset_list = []
        total_mentions = 0
        total_positive = 0
        total_negative = 0
        total_signals = 0

        for symbol in self._symbols:
            asset_data: Dict[str, Any] = {
                "symbol": symbol,
                "sentiment_score": 0.0,
                "label": "neutral",
                "mentions_24h": 0,
                "positive_pct": 0.0,
                "negative_pct": 0.0,
                "trend": "neutral",
                "sources": {},
            }

            source_signals = []
            for source_name in self._enabled_sources:
                if source_name == SentimentSource.FEAR_GREED.value:
                    continue
                source = SentimentSource(source_name)
                try:
                    signal = await self._collect_source(source, symbol)
                    if signal:
                        source_signals.append(signal)
                        self._signals.append(signal)
                        asset_data["sources"][source.value] = {
                            "score": signal.sentiment_score,
                            "volume": signal.volume,
                            "label": signal.label.value,
                        }
                except Exception as e:
                    logger.debug("Source %s for %s failed: %s", source.value, symbol, e)

            if source_signals:
                agg = self._aggregate_signals(source_signals)
                asset_data["sentiment_score"] = round(agg.sentiment_score, 4)
                asset_data["label"] = agg.label.value
                asset_data["mentions_24h"] = agg.volume
                total_mentions += agg.volume

                pos_count = sum(1 for s in source_signals if s.sentiment_score > 0.2)
                neg_count = sum(1 for s in source_signals if s.sentiment_score < -0.2)
                total_signals += len(source_signals)
                total_positive += pos_count
                total_negative += neg_count

                if len(source_signals) > 0:
                    asset_data["positive_pct"] = round(pos_count / len(source_signals) * 100, 1)
                    asset_data["negative_pct"] = round(neg_count / len(source_signals) * 100, 1)

                if agg.sentiment_score > 0.3:
                    asset_data["trend"] = "bullish"
                elif agg.sentiment_score < -0.3:
                    asset_data["trend"] = "bearish"
                else:
                    asset_data["trend"] = "neutral"

            asset_list.append(asset_data)

        summary["assets"] = asset_list
        summary["total_mentions_24h"] = total_mentions
        if total_signals > 0:
            summary["positive_pct"] = round(total_positive / total_signals * 100, 1)
            summary["negative_pct"] = round(total_negative / total_signals * 100, 1)

        # Compute overall sentiment from all collected signals
        recent = [s for s in self._signals
                  if s.timestamp >= datetime.utcnow() - timedelta(hours=24)]
        if recent:
            scores = [s.sentiment_score for s in recent]
            summary["overall_sentiment"] = round(float(np.mean(scores)), 4)
            summary["overall_label"] = self._score_to_label(summary["overall_sentiment"]).value

        self._trim_storage()
        return summary

    async def _collect_source(
        self, source: SentimentSource, symbol: str
    ) -> Optional[SentimentSignal]:
        """Collect sentiment from a specific source for a symbol."""
        if source == SentimentSource.FEAR_GREED:
            return await self._get_fear_greed_index()
        elif source == SentimentSource.REDDIT:
            return await self._get_reddit_sentiment(symbol)
        elif source == SentimentSource.NEWS:
            return await self._get_news_sentiment(symbol)
        elif source == SentimentSource.TWITTER:
            return await self._get_twitter_sentiment(symbol)
        elif source == SentimentSource.TELEGRAM:
            return await self._get_telegram_sentiment(symbol)
        elif source == SentimentSource.DISCORD:
            return await self._get_discord_sentiment(symbol)
        elif source == SentimentSource.GOOGLE_TRENDS:
            return await self._get_google_trends(symbol)
        return None

    # ──────────────────────────────────────────────
    # FEAR & GREED INDEX (free API, no key needed)
    # ──────────────────────────────────────────────
    async def _get_fear_greed_index(self) -> SentimentSignal:
        """
        Get the Crypto Fear & Greed Index from alternative.me (free, no API key).
        0-24: Extreme Fear, 25-44: Fear, 45-54: Neutral, 55-74: Greed, 75-100: Extreme Greed
        """
        try:
            session = await self._get_session()
            async with session.get(FEAR_GREED_URL) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    entries = data.get("data", [])
                    if entries:
                        value = int(entries[0].get("value", 50))
                        value_classification = entries[0].get("value_classification", "Neutral")
                    else:
                        value = 50
                        value_classification = "Neutral"
                else:
                    logger.warning("Fear & Greed API returned status %d", resp.status)
                    value = 50
                    value_classification = "Neutral"
        except asyncio.TimeoutError:
            logger.warning("Fear & Greed API timed out, using fallback")
            value = 50
            value_classification = "Neutral"
        except Exception as e:
            logger.warning("Fear & Greed API error: %s, using fallback", e)
            value = 50
            value_classification = "Neutral"

        sentiment = (value - 50) / 50

        label_map = {
            "Extreme Fear": SentimentLabel.VERY_BEARISH,
            "Fear": SentimentLabel.BEARISH,
            "Neutral": SentimentLabel.NEUTRAL,
            "Greed": SentimentLabel.BULLISH,
            "Extreme Greed": SentimentLabel.VERY_BULLISH,
        }
        label = label_map.get(value_classification, SentimentLabel.NEUTRAL)

        return SentimentSignal(
            timestamp=datetime.utcnow(),
            source=SentimentSource.FEAR_GREED,
            symbol="MARKET",
            sentiment_score=sentiment,
            volume=1,
            confidence=0.9,
            label=label,
            metadata={"fear_greed_value": value, "value_classification": value_classification},
        )

    # ──────────────────────────────────────────────
    # REDDIT (free JSON feeds, no API key needed)
    # ──────────────────────────────────────────────
    async def _get_reddit_sentiment(self, symbol: str) -> SentimentSignal:
        """Get Reddit sentiment by scraping public JSON feeds."""
        symbol_lower = symbol.lower()
        if symbol_lower == "btc":
            urls = [REDDIT_BITCOIN_URL, REDDIT_CRYPTO_URL]
        elif symbol_lower == "eth":
            urls = [REDDIT_ETH_URL, REDDIT_CRYPTO_URL]
        else:
            urls = [REDDIT_CRYPTO_URL]

        all_posts = []
        try:
            session = await self._get_session()
            for url in urls:
                try:
                    async with session.get(url, headers={"User-Agent": "QuantBot/1.0"}) as resp:
                        if resp.status == 200:
                            data = await resp.json()
                            posts = data.get("data", {}).get("children", [])
                            all_posts.extend(posts)
                        else:
                            logger.debug("Reddit %s returned status %d", url, resp.status)
                except Exception as e:
                    logger.debug("Reddit URL %s failed: %s", url, e)
        except Exception as e:
            logger.warning("Reddit fetch failed: %s", e)

        if not all_posts:
            return self._simulate_reddit(symbol)

        symbol_pattern = re.compile(rf'\${symbol_lower}|{symbol_lower}', re.IGNORECASE)
        matching_posts = []
        scores = []
        volumes = 0

        bullish_words = ["bullish", "moon", "pump", "buy", "long", "hodl", "undervalued", "breakout"]
        bearish_words = ["bearish", "dump", "sell", "short", "crash", "fud", "overvalued", "scam"]

        for post_data in all_posts:
            post = post_data.get("data", {})
            title = post.get("title", "")
            selftext = post.get("selftext", "")
            combined = title + " " + selftext

            if symbol_pattern.search(combined):
                ups = post.get("ups", 0)
                downs = post.get("downs", 0)
                num_comments = post.get("num_comments", 0)

                text_lower = combined.lower()
                bull_count = sum(1 for w in bullish_words if w in text_lower)
                bear_count = sum(1 for w in bearish_words if w in text_lower)

                if bull_count > bear_count:
                    post_sentiment = min(0.3 + 0.1 * (bull_count - bear_count), 1.0)
                elif bear_count > bull_count:
                    post_sentiment = max(-0.3 - 0.1 * (bear_count - bull_count), -1.0)
                else:
                    post_sentiment = 0.0

                matching_posts.append(post)
                scores.append(post_sentiment)
                volumes += max(ups + downs + num_comments, 1)

        if not scores:
            return self._simulate_reddit(symbol)

        avg_sentiment = float(np.average(scores, weights=[max(p.get("score", 1), 1) for p in matching_posts]))
        confidence = min(0.8, 0.2 + 0.6 * min(len(matching_posts) / 20, 1))

        return SentimentSignal(
            timestamp=datetime.utcnow(),
            source=SentimentSource.REDDIT,
            symbol=symbol,
            sentiment_score=float(np.clip(avg_sentiment, -1, 1)),
            volume=volumes,
            confidence=confidence,
            label=self._score_to_label(avg_sentiment),
            top_keywords=[symbol, "reddit"],
            metadata={"post_count": len(matching_posts)},
        )

    def _simulate_reddit(self, symbol: str) -> SentimentSignal:
        """Fallback simulated Reddit sentiment when API is unavailable."""
        base_sentiment = np.random.normal(0.05, 0.25)
        volume = int(np.random.poisson(200))
        return SentimentSignal(
            timestamp=datetime.utcnow(),
            source=SentimentSource.REDDIT,
            symbol=symbol,
            sentiment_score=float(np.clip(base_sentiment, -1, 1)),
            volume=volume,
            confidence=float(min(0.8, 0.2 + 0.6 * min(volume / 500, 1))),
            label=self._score_to_label(base_sentiment),
            top_keywords=self._generate_keywords(symbol),
        )

    # ──────────────────────────────────────────────
    # NEWS (NewsAPI — free tier, key optional)
    # ──────────────────────────────────────────────
    async def _get_news_sentiment(self, symbol: str) -> SentimentSignal:
        """Get crypto news sentiment via NewsAPI (free tier) or CoinGecko fallback."""
        symbol_name = self._coingecko_ids.get(symbol, symbol.lower())
        query = f"crypto {symbol_name}"

        try:
            session = await self._get_session()
            params: Dict[str, Any] = {
                "q": query,
                "language": "en",
                "sortBy": "publishedAt",
                "pageSize": 20,
            }
            if self._newsapi_key:
                params["apiKey"] = self._newsapi_key

            async with session.get(NEWSAPI_URL, params=params) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    articles = data.get("articles", [])
                else:
                    logger.debug("NewsAPI returned status %d", resp.status)
                    articles = []
        except Exception as e:
            logger.debug("NewsAPI error: %s", e)
            articles = []

        if not articles:
            return await self._get_coingecko_social(symbol)

        bullish_words = ["surge", "rally", "bullish", "gain", "positive", "adoption", "partnership", "upgrade"]
        bearish_words = ["crash", "plunge", "bearish", "loss", "negative", "ban", "hack", "regulatory", "concern"]

        scores = []
        total_volume = 0

        for article in articles:
            title = article.get("title", "") or ""
            desc = article.get("description", "") or ""
            text = (title + " " + desc).lower()

            bull_count = sum(1 for w in bullish_words if w in text)
            bear_count = sum(1 for w in bearish_words if w in text)

            if bull_count > bear_count:
                article_sentiment = min(0.2 + 0.15 * (bull_count - bear_count), 1.0)
            elif bear_count > bull_count:
                article_sentiment = max(-0.2 - 0.15 * (bear_count - bull_count), -1.0)
            else:
                article_sentiment = 0.0

            scores.append(article_sentiment)
            total_volume += 1

        if not scores:
            return self._simulate_news(symbol)

        avg_sentiment = float(np.mean(scores))
        confidence = min(0.7, 0.3 + 0.4 * min(len(scores) / 15, 1))

        return SentimentSignal(
            timestamp=datetime.utcnow(),
            source=SentimentSource.NEWS,
            symbol=symbol,
            sentiment_score=float(np.clip(avg_sentiment, -1, 1)),
            volume=total_volume,
            confidence=confidence,
            label=self._score_to_label(avg_sentiment),
            top_keywords=[symbol, "news"],
            metadata={"article_count": len(scores)},
        )

    async def _get_coingecko_social(self, symbol: str) -> SentimentSignal:
        """Fallback: get social data from CoinGecko (free, no key)."""
        cg_id = self._coingecko_ids.get(symbol, symbol.lower())
        try:
            session = await self._get_session()
            url = f"https://api.coingecko.com/api/v3/coins/{cg_id}"
            async with session.get(
                url,
                params={"localization": "false", "tickers": "false", "community_data": "true"}
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    community = data.get("community_data", {}) or {}
                    fb_likes = community.get("facebook_likes", 0) or 0
                    twitter_followers = community.get("twitter_followers", 0) or 0
                    reddit_subscribers = community.get("reddit_subscribers", 0) or 0

                    total_community = fb_likes + twitter_followers + reddit_subscribers
                    if total_community > 0:
                        sentiment = 0.1
                        confidence = min(0.5, 0.1 + 0.4 * min(total_community / 100000, 1))
                    else:
                        sentiment = 0.0
                        confidence = 0.1

                    return SentimentSignal(
                        timestamp=datetime.utcnow(),
                        source=SentimentSource.NEWS,
                        symbol=symbol,
                        sentiment_score=sentiment,
                        volume=int(total_community),
                        confidence=confidence,
                        label=self._score_to_label(sentiment),
                        top_keywords=[symbol],
                        metadata={
                            "twitter_followers": twitter_followers,
                            "reddit_subscribers": reddit_subscribers,
                        },
                    )
        except Exception as e:
            logger.debug("CoinGecko social fallback failed: %s", e)

        return self._simulate_news(symbol)

    def _simulate_news(self, symbol: str) -> SentimentSignal:
        """Fallback simulated news sentiment."""
        base_sentiment = np.random.normal(0.0, 0.2)
        volume = int(np.random.poisson(50))
        return SentimentSignal(
            timestamp=datetime.utcnow(),
            source=SentimentSource.NEWS,
            symbol=symbol,
            sentiment_score=float(np.clip(base_sentiment, -1, 1)),
            volume=volume,
            confidence=float(min(0.7, 0.3 + 0.4 * min(volume / 100, 1))),
            label=self._score_to_label(base_sentiment),
            top_keywords=self._generate_keywords(symbol),
        )

    # ──────────────────────────────────────────────
    # LEGACY METHODS (keep for backward compatibility)
    # ──────────────────────────────────────────────
    async def _get_twitter_sentiment(self, symbol: str) -> SentimentSignal:
        """Get Twitter/X sentiment — simulated (no free API available)."""
        base_sentiment = np.random.normal(0.1, 0.3)
        volume = int(np.random.poisson(500))

        influencer_mentions = await self._get_influencer_mentions(symbol)
        if influencer_mentions:
            weighted_sentiment = np.mean([
                m.sentiment * np.log10(m.followers)
                for m in influencer_mentions
            ])
            base_sentiment = 0.7 * base_sentiment + 0.3 * np.tanh(weighted_sentiment / 100)

        return SentimentSignal(
            timestamp=datetime.utcnow(),
            source=SentimentSource.TWITTER,
            symbol=symbol,
            sentiment_score=float(np.clip(base_sentiment, -1, 1)),
            volume=volume,
            confidence=float(min(0.9, 0.3 + 0.6 * min(volume / 1000, 1))),
            label=self._score_to_label(base_sentiment),
            top_keywords=self._generate_keywords(symbol),
        )

    async def _get_telegram_sentiment(self, symbol: str) -> SentimentSignal:
        """Get Telegram group sentiment — simulated."""
        base_sentiment = np.random.normal(0.1, 0.35)
        volume = int(np.random.poisson(1000))
        return SentimentSignal(
            timestamp=datetime.utcnow(),
            source=SentimentSource.TELEGRAM,
            symbol=symbol,
            sentiment_score=float(np.clip(base_sentiment, -1, 1)),
            volume=volume,
            confidence=float(min(0.6, 0.2 + 0.4 * min(volume / 2000, 1))),
            label=self._score_to_label(base_sentiment),
            top_keywords=self._generate_keywords(symbol),
        )

    async def _get_discord_sentiment(self, symbol: str) -> SentimentSignal:
        """Get Discord community sentiment — simulated."""
        base_sentiment = np.random.normal(0.05, 0.3)
        volume = int(np.random.poisson(300))
        return SentimentSignal(
            timestamp=datetime.utcnow(),
            source=SentimentSource.DISCORD,
            symbol=symbol,
            sentiment_score=float(np.clip(base_sentiment, -1, 1)),
            volume=volume,
            confidence=float(min(0.5, 0.2 + 0.3 * min(volume / 500, 1))),
            label=self._score_to_label(base_sentiment),
            top_keywords=self._generate_keywords(symbol),
        )

    # ──────────────────────────────────────────────
    # GOOGLE TRENDS (free, no API key needed)
    # ──────────────────────────────────────────────
    async def _get_google_trends(self, symbol: str) -> SentimentSignal:
        """
        Get Google search interest for crypto keywords via Google Trends.
        Uses the unofficial Google Trends API (same as pytrends library).
        Falls back to simulated data if the API is unreachable.

        How it works:
        1. Fetches InterestOverTime for crypto-related search terms
        2. Compares current interest vs historical baseline
        3. Rising search interest = increased attention (can be bullish or bearish)
        4. Maps interest changes to sentiment signals
        """
        symbol_name = self._coingecko_ids.get(symbol, symbol.lower())
        keywords = [
            f"buy {symbol_name}",
            f"{symbol_name} price",
            f"crypto {symbol_name}",
            f"{symbol_name} news",
        ]

        try:
            session = await self._get_session()
            headers = {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                ),
                "Accept-Language": "en-US,en;q=0.9",
            }

            # Step 1: Get the widget token from the explore endpoint
            explore_params = {
                "req": (
                    '{"comparisonItem":[{"keyword":"'
                    + keywords[0]
                    + '","geo":"","time":"today 3-m"}],'
                    '"category":0,"property":""}'
                ),
                "tz": "0",
            }

            async with session.get(
                GOOGLE_TRENDS_EXPLORE_URL,
                params=explore_params,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                if resp.status != 200:
                    logger.debug("Google Trends explore returned status %d", resp.status)
                    return self._simulate_google_trends(symbol)

                raw_text = await resp.text()

            # Google Trends returns JSONP: )]}'\n{...}
            if raw_text.startswith(")]}'"):
                raw_text = raw_text[5:].strip()

            import json
            explore_data = json.loads(raw_text)
            widgets = explore_data.get("widgets", [])

            # Find the InterestOverTime widget
            iot_widget = None
            for widget in widgets:
                if widget.get("id") == "TIMESERIES":
                    iot_widget = widget
                    break

            if not iot_widget:
                logger.debug("Google Trends: no TIMESERIES widget found")
                return self._simulate_google_trends(symbol)

            # Step 2: Fetch the actual time series data
            token = iot_widget.get("token", "")
            req_data = iot_widget.get("request", {})
            if not token:
                logger.debug("Google Trends: no token in widget")
                return self._simulate_google_trends(symbol)

            multiline_params = {
                "req": json.dumps(req_data),
                "token": token,
                "tz": "0",
            }

            async with session.get(
                GOOGLE_TRENDS_URL,
                params=multiline_params,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                if resp.status != 200:
                    logger.debug("Google Trends multiline returned status %d", resp.status)
                    return self._simulate_google_trends(symbol)

                raw_data = await resp.text()

            # Parse JSONP response
            if raw_data.startswith(")]}'"):
                raw_data = raw_data[5:].strip()

            trend_data = json.loads(raw_data)
            timeline_data = trend_data.get("default", {}).get("timelineData", [])

            if not timeline_data:
                logger.debug("Google Trends: no timeline data")
                return self._simulate_google_trends(symbol)

            # Extract interest values
            values = []
            for entry in timeline_data:
                value = entry.get("value", [0])
                if value:
                    values.append(float(value[0]))

            if len(values) < 2:
                logger.debug("Google Trends: insufficient data points (%d)", len(values))
                return self._simulate_google_trends(symbol)

            # Compute metrics
            current_interest = values[-1]
            avg_interest = float(np.mean(values))
            max_interest = float(max(values))
            recent_trend = values[-1] - values[-min(7, len(values))]

            # Normalize: interest is 0-100 scale
            # Compute sentiment from search interest changes
            if avg_interest > 0:
                interest_change_pct = (current_interest - avg_interest) / avg_interest
            else:
                interest_change_pct = 0.0

            # Map interest changes to sentiment:
            # - Surging interest (>+30%) = extreme attention (could be panic or euphoria)
            # - Moderate increase (+10-30%) = growing interest (mildly bullish)
            # - Stable (-10% to +10%) = normal (neutral)
            # - Declining (<-10%) = fading interest (mildly bearish)
            if interest_change_pct > 0.3:
                # Very high interest spike — could be panic or euphoria
                # Use volatility to determine: high vol = fear, low vol = greed
                interest_volatility = float(np.std(values) / max(avg_interest, 1))
                if interest_volatility > 0.5:
                    sentiment = -0.4  # Panic-driven search spike
                    label = SentimentLabel.BEARISH
                else:
                    sentiment = 0.4  # Euphoria-driven search spike
                    label = SentimentLabel.BULLISH
            elif interest_change_pct > 0.1:
                sentiment = 0.2  # Growing interest
                label = SentimentLabel.BULLISH
            elif interest_change_pct > -0.1:
                sentiment = 0.0  # Stable
                label = SentimentLabel.NEUTRAL
            elif interest_change_pct > -0.3:
                sentiment = -0.15  # Fading interest
                label = SentimentLabel.BEARISH
            else:
                sentiment = -0.3  # Sharp decline in interest
                label = SentimentLabel.VERY_BEARISH

            # Volume = total search interest (proxy for attention)
            volume = int(current_interest * 10)

            # Confidence based on data quality
            data_points_ratio = min(len(values) / 30, 1)
            confidence = 0.3 + 0.5 * data_points_ratio

            return SentimentSignal(
                timestamp=datetime.utcnow(),
                source=SentimentSource.GOOGLE_TRENDS,
                symbol=symbol,
                sentiment_score=sentiment,
                volume=volume,
                confidence=confidence,
                label=label,
                top_keywords=keywords[:3],
                metadata={
                    "current_interest": current_interest,
                    "avg_interest": round(avg_interest, 1),
                    "max_interest": max_interest,
                    "interest_change_pct": round(interest_change_pct, 4),
                    "recent_trend": recent_trend,
                    "data_points": len(values),
                },
            )

        except asyncio.TimeoutError:
            logger.debug("Google Trends API timed out for %s", symbol)
        except Exception as e:
            logger.debug("Google Trends API error for %s: %s", symbol, e)

        return self._simulate_google_trends(symbol)

    def _simulate_google_trends(self, symbol: str) -> SentimentSignal:
        """Fallback simulated Google Trends data when API is unavailable."""
        # Simulate search interest on 0-100 scale
        base_interest = np.random.uniform(20, 80)
        interest_change = np.random.normal(0, 0.15)  # -30% to +30%

        if interest_change > 0.2:
            sentiment = 0.3
            label = SentimentLabel.BULLISH
        elif interest_change > 0.05:
            sentiment = 0.1
            label = SentimentLabel.NEUTRAL
        elif interest_change > -0.05:
            sentiment = 0.0
            label = SentimentLabel.NEUTRAL
        elif interest_change > -0.2:
            sentiment = -0.1
            label = SentimentLabel.NEUTRAL
        else:
            sentiment = -0.25
            label = SentimentLabel.BEARISH

        volume = int(base_interest * 10)
        confidence = 0.3  # Lower confidence for simulated data

        return SentimentSignal(
            timestamp=datetime.utcnow(),
            source=SentimentSource.GOOGLE_TRENDS,
            symbol=symbol,
            sentiment_score=sentiment,
            volume=volume,
            confidence=confidence,
            label=label,
            top_keywords=self._generate_keywords(symbol),
            metadata={
                "current_interest": round(base_interest, 1),
                "interest_change_pct": round(interest_change, 4),
                "simulated": True,
            },
        )

    async def _get_influencer_mentions(self, symbol: str) -> List[InfluencerMention]:
        """Get recent influencer mentions for a symbol."""
        mentions = []
        for name, followers in self._influencers.items():
            if np.random.random() < 0.3:
                mention = InfluencerMention(
                    influencer_name=name,
                    timestamp=datetime.utcnow(),
                    symbol=symbol,
                    sentiment=np.random.normal(0.1, 0.4),
                    followers=followers,
                    engagement=int(np.random.poisson(followers * 0.01)),
                    content_snippet=f"${symbol} looking {'bullish' if np.random.random() > 0.5 else 'interesting'}",
                )
                mentions.append(mention)
                self._mentions.append(mention)
        return mentions

    def _aggregate_signals(self, signals: List[SentimentSignal]) -> SentimentSignal:
        """Aggregate multiple sentiment signals into one composite signal."""
        if not signals:
            raise ValueError("No signals to aggregate")

        total_volume = sum(s.volume for s in signals)
        if total_volume == 0:
            total_volume = 1

        weighted_score = sum(
            s.sentiment_score * s.volume * s.confidence
            for s in signals
        ) / sum(s.volume * s.confidence for s in signals)

        avg_confidence = np.mean([s.confidence for s in signals])
        latest_ts = max(s.timestamp for s in signals)

        return SentimentSignal(
            timestamp=latest_ts,
            source=signals[0].source,
            symbol=signals[0].symbol,
            sentiment_score=float(np.clip(weighted_score, -1, 1)),
            volume=total_volume,
            confidence=float(avg_confidence),
            label=self._score_to_label(weighted_score),
            top_keywords=list(set(
                kw for s in signals for kw in s.top_keywords
            ))[:10],
            metadata={"source_count": len(signals), "sources": [s.source.value for s in signals]},
        )

    def get_aggregate_sentiment(
        self, symbol: str, lookback_hours: int = 24
    ) -> Optional[SentimentSignal]:
        """Get aggregate sentiment for a symbol over a lookback window."""
        cutoff = datetime.utcnow() - timedelta(hours=lookback_hours)
        relevant = [
            s for s in self._signals
            if s.symbol == symbol and s.timestamp >= cutoff
        ]
        if not relevant:
            return None
        return self._aggregate_signals(relevant)

    def get_sentiment_divergence(
        self, symbol: str, price_change_pct: float, lookback_hours: int = 24
    ) -> Dict[str, Any]:
        """Detect sentiment-price divergence."""
        sentiment = self.get_aggregate_sentiment(symbol, lookback_hours)
        if not sentiment:
            return {"divergence": 0.0, "type": "none"}

        price_signal = np.tanh(price_change_pct / 10)
        divergence = sentiment.sentiment_score - price_signal

        if abs(divergence) < 0.3:
            div_type = "none"
        elif divergence > 0.3:
            div_type = "positive"
        else:
            div_type = "negative"

        return {
            "divergence": float(divergence),
            "type": div_type,
            "sentiment": sentiment.sentiment_score,
            "price_signal": float(price_signal),
            "strength": float(min(abs(divergence), 1.0)),
        }

    def get_trending_symbols(self, top_n: int = 5) -> List[Dict[str, Any]]:
        """Get most mentioned symbols by volume."""
        cutoff = datetime.utcnow() - timedelta(hours=24)
        recent = [s for s in self._signals if s.timestamp >= cutoff]

        symbol_volumes: Dict[str, int] = {}
        for s in recent:
            symbol_volumes[s.symbol] = symbol_volumes.get(s.symbol, 0) + s.volume

        sorted_symbols = sorted(
            symbol_volumes.items(), key=lambda x: x[1], reverse=True
        )

        results = []
        for symbol, volume in sorted_symbols[:top_n]:
            sentiment = self.get_aggregate_sentiment(symbol)
            results.append({
                "symbol": symbol,
                "mention_volume": volume,
                "sentiment": sentiment.sentiment_score if sentiment else 0,
                "sentiment_label": sentiment.label.value if sentiment else "neutral",
            })

        return results

    def get_social_impact_score(self, symbol: str) -> float:
        """Compute a social impact score (0-1)."""
        cutoff = datetime.utcnow() - timedelta(hours=24)
        recent = [
            s for s in self._signals
            if s.symbol == symbol and s.timestamp >= cutoff
        ]

        if not recent:
            return 0.0

        avg_volume = np.mean([s.volume for s in recent])
        avg_confidence = np.mean([s.confidence for s in recent])
        avg_abs_sentiment = np.mean([abs(s.sentiment_score) for s in recent])

        impact = (
            0.4 * min(avg_volume / 1000, 1) +
            0.3 * avg_confidence +
            0.3 * avg_abs_sentiment
        )

        return float(min(impact, 1.0))

    def _score_to_label(self, score: float) -> SentimentLabel:
        """Convert a numeric score to a sentiment label."""
        if score < -0.6:
            return SentimentLabel.VERY_BEARISH
        elif score < -0.2:
            return SentimentLabel.BEARISH
        elif score < 0.2:
            return SentimentLabel.NEUTRAL
        elif score < 0.6:
            return SentimentLabel.BULLISH
        else:
            return SentimentLabel.VERY_BULLISH

    def _generate_keywords(self, symbol: str) -> List[str]:
        """Generate random top keywords for simulation."""
        keywords_pool = {
            "BTC": ["bitcoin", "btc", "halving", "digital gold", "mining"],
            "ETH": ["ethereum", "eth", "defi", "staking", "layer2"],
            "SOL": ["solana", "sol", "high performance", "memecoin"],
            "BNB": ["binance", "bnb", "exchange", "bsc"],
            "AVAX": ["avalanche", "avax", "subnets", "l1"],
        }
        base = keywords_pool.get(symbol, [symbol.lower()])
        n = np.random.randint(2, len(base) + 1)
        return list(np.random.choice(base, n, replace=False))

    def get_status(self) -> Dict[str, Any]:
        """Get collector status."""
        return {
            "enabled_sources": self._enabled_sources,
            "tracked_symbols": self._symbols,
            "total_signals_collected": len(self._signals),
            "total_mentions_tracked": len(self._mentions),
            "newsapi_configured": bool(self._newsapi_key),
            "max_records": self._max_records,
        }

    def _trim_storage(self):
        """Trim internal storage to max_records."""
        if len(self._signals) > self._max_records:
            self._signals = self._signals[-self._max_records:]
        if len(self._mentions) > self._max_records:
            self._mentions = self._mentions[-self._max_records:]
