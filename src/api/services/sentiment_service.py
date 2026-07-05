"""
Sentiment Service
=================
Service layer for sentiment analysis. Bridges the SocialSentimentCollector
with the API layer, providing formatted responses and OpenAI-powered
sentiment analysis for predictions.
"""

import json
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

from alternative_data.social_sentiment import SocialSentimentCollector
from api.models.sentiment import AssetSentiment, SentimentSourceData, SentimentSummaryResponse

logger = logging.getLogger(__name__)


class SentimentService:
    """Service for sentiment data operations."""

    def __init__(self, collector: SocialSentimentCollector):
        self._collector = collector

    async def get_summary(self) -> SentimentSummaryResponse:
        """Get formatted sentiment summary for the dashboard."""
        raw = await self._collector.collect_summary()

        assets = []
        for asset in raw.get("assets", []):
            sources = {}
            for src_name, src_data in asset.get("sources", {}).items():
                sources[src_name] = SentimentSourceData(
                    score=src_data.get("score", 0.0),
                    volume=src_data.get("volume", 0),
                    label=src_data.get("label", "neutral"),
                )
            assets.append(AssetSentiment(
                symbol=asset.get("symbol", ""),
                sentiment_score=asset.get("sentiment_score", 0.0),
                label=asset.get("label", "neutral"),
                mentions_24h=asset.get("mentions_24h", 0),
                positive_pct=asset.get("positive_pct", 0.0),
                negative_pct=asset.get("negative_pct", 0.0),
                trend=asset.get("trend", "neutral"),
                sources=sources,
            ))

        return SentimentSummaryResponse(
            fear_greed_index=raw.get("fear_greed_index"),
            fear_greed_label=raw.get("fear_greed_label"),
            overall_sentiment=raw.get("overall_sentiment", 0.0),
            overall_label=raw.get("overall_label", "neutral"),
            total_mentions_24h=raw.get("total_mentions_24h", 0),
            positive_pct=raw.get("positive_pct", 0.0),
            negative_pct=raw.get("negative_pct", 0.0),
            sources=raw.get("sources", {}),
            assets=assets,
            updated_at=raw.get("updated_at", datetime.utcnow().isoformat()),
        )

    def get_sentiment_for_predictions(self) -> Dict[str, Any]:
        """
        Get a compact sentiment snapshot for inclusion in prediction responses.
        Returns a dict suitable for merging into the predictions endpoint response.
        """
        # Get aggregate sentiment for each tracked symbol
        assets_data = []
        for symbol in self._collector._symbols:
            agg = self._collector.get_aggregate_sentiment(symbol, lookback_hours=24)
            if agg:
                assets_data.append({
                    "symbol": symbol,
                    "score": agg.sentiment_score,
                    "label": agg.label.value,
                    "volume": agg.volume,
                    "confidence": agg.confidence,
                })

        # Get trending symbols
        trending = self._collector.get_trending_symbols(top_n=5)

        # Get overall sentiment
        overall = 0.0
        if assets_data:
            overall = sum(a["score"] for a in assets_data) / len(assets_data)

        return {
            "overall_sentiment": round(overall, 4),
            "overall_label": self._score_to_label(overall),
            "assets": assets_data,
            "trending": trending,
            "fear_greed_index": self._get_fear_greed_value(),
        }

    def _get_fear_greed_value(self) -> Optional[int]:
        """Get the latest Fear & Greed value from stored signals."""
        for signal in reversed(self._collector._signals):
            if signal.source.value == "fear_greed":
                return signal.metadata.get("fear_greed_value")
        return None

    def _score_to_label(self, score: float) -> str:
        """Convert numeric score to label string."""
        if score < -0.6:
            return "very_bearish"
        elif score < -0.2:
            return "bearish"
        elif score < 0.2:
            return "neutral"
        elif score < 0.6:
            return "bullish"
        else:
            return "very_bullish"

    async def get_openai_sentiment_analysis(self, openai_client: Any, model: str) -> Dict[str, Any]:
        """
        Use OpenAI to analyze and format sentiment data for AI predictions.
        Returns structured sentiment analysis that can be fed into the prediction engine.

        Args:
            openai_client: OpenAI client instance (or None to skip)
            model: OpenAI model name to use

        Returns:
            Dict with sentiment analysis results, or empty dict if OpenAI unavailable
        """
        if not openai_client:
            logger.info("OpenAI not available, skipping sentiment analysis")
            return {}

        try:
            # Collect raw sentiment data
            summary = await self._collector.collect_summary()

            # Build a compact prompt for OpenAI
            assets_summary = []
            for asset in summary.get("assets", []):
                assets_summary.append(
                    f"{asset['symbol']}: score={asset['sentiment_score']:.2f}, "
                    f"label={asset['label']}, mentions={asset['mentions_24h']}, "
                    f"positive={asset['positive_pct']}%, negative={asset['negative_pct']}%"
                )

            prompt = (
                "You are a crypto sentiment analyst. Analyze the following social sentiment data "
                "and provide a structured JSON analysis for trading predictions.\n\n"
                f"Fear & Greed Index: {summary.get('fear_greed_index', 'N/A')} "
                f"({summary.get('fear_greed_label', 'N/A')})\n"
                f"Overall Sentiment: {summary.get('overall_sentiment', 0):.2f} "
                f"({summary.get('overall_label', 'neutral')})\n"
                f"Total Mentions (24h): {summary.get('total_mentions_24h', 0)}\n"
                f"Positive %: {summary.get('positive_pct', 0)}%\n"
                f"Negative %: {summary.get('negative_pct', 0)}%\n\n"
                "Per-asset breakdown:\n" + "\n".join(assets_summary) + "\n\n"
                "Respond with ONLY a JSON object in this exact format:\n"
                '{\n'
                '  "market_mood": "bearish|neutral|bullish",\n'
                '  "mood_score": -1.0 to 1.0,\n'
                '  "confidence": 0.0 to 1.0,\n'
                '  "key_drivers": ["driver1", "driver2"],\n'
                '  "assets": {\n'
                '    "BTC": {"sentiment_adjustment": -0.5 to 0.5, "reason": "brief reason"},\n'
                '    ...\n'
                '  },\n'
                '  "prediction_bias": "bearish|neutral|bullish",\n'
                '  "bias_strength": 0.0 to 1.0,\n'
                '  "summary": "one sentence summary"\n'
                '}'
            )

            response = openai_client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are a crypto sentiment analyst. Return ONLY valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=500,
                temperature=0.3,
            )

            content = response.choices[0].message.content.strip()
            # Strip markdown code fences if present
            if content.startswith("```"):
                content = content.split("\n", 1)[-1]
                if content.endswith("```"):
                    content = content[:-3]
                content = content.strip()

            analysis = json.loads(content)
            logger.info("OpenAI sentiment analysis completed successfully")
            return analysis

        except Exception as e:
            logger.warning(f"OpenAI sentiment analysis failed: {e}")
            return {}
