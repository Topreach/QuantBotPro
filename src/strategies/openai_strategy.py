"""
OpenAI-Powered Strategy
=======================
Uses OpenAI GPT models to analyze market context (technical indicators, sentiment,
news, macro data) and generate directional trading signals.

This strategy runs alongside traditional technical strategies and feeds into the
ensemble engine. It provides a fundamental/macro-informed signal that complements
purely technical approaches.

Architecture:
- The strategy collects market context once per tick for all tracked symbols
- Calls OpenAI with a structured prompt asking for per-symbol directional bias
- Returns Signal objects compatible with the ensemble engine
- If OpenAI is unavailable or fails, returns neutral signals (graceful degradation)
- The ensemble engine naturally weights this signal based on its track record
"""

import json
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .base_strategy import BaseStrategy, Signal

logger = logging.getLogger(__name__)

# Default system prompt for the OpenAI trading analyst
DEFAULT_SYSTEM_PROMPT = (
    "You are an expert crypto trading analyst. Analyze the provided market context "
    "and output a structured trading signal for each asset. "
    "Consider technical indicators, social sentiment, news sentiment, and macro conditions. "
    "Respond with ONLY valid JSON, no markdown, no explanation."
)

# Default user prompt template — filled with live market data
DEFAULT_USER_PROMPT_TEMPLATE = (
    "Analyze the following market context and provide a trading signal for each asset.\n\n"
    "{market_context}\n\n"
    "Respond with ONLY a JSON object in this exact format, no markdown:\n"
    '{\n'
    '  "analysis_timestamp": 1234567890,\n'
    '  "market_regime": "trending|mean_reverting|volatile|neutral",\n'
    '  "overall_bias": "bullish|bearish|neutral",\n'
    '  "assets": {\n'
    '    "BTC": {\n'
    '      "direction": 1.0,\n'
    '      "confidence": 0.75,\n'
    '      "reasoning": "brief reason",\n'
    '      "key_levels": {"support": 60000, "resistance": 65000}\n'
    '    },\n'
    '    "ETH": {\n'
    '      "direction": -0.5,\n'
    '      "confidence": 0.60,\n'
    '      "reasoning": "brief reason",\n'
    '      "key_levels": {"support": 3000, "resistance": 3500}\n'
    '    }\n'
    '  },\n'
    '  "summary": "one sentence summary of market conditions"\n'
    '}\n\n'
    'Direction: -1.0 (strong short) to 1.0 (strong long), 0.0 = neutral.\n'
    'Confidence: 0.0 (uncertain) to 1.0 (highly confident).'
)


class OpenAIStrategy(BaseStrategy):
    """
    AI-powered trading strategy that uses OpenAI GPT models to analyze
    market context and generate directional signals.

    This strategy collects technical indicators, sentiment data, news headlines,
    and macro conditions, then asks GPT to provide a structured trading signal.

    Key features:
    - Runs once per tick for all symbols (batched API call)
    - Graceful degradation when OpenAI is unavailable
    - Configurable system prompt and temperature
    - Caches the last response for resilience
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__("openai", params)
        self._params = params or {}

        # OpenAI configuration
        self._api_key: str = ""
        self._model: str = self._params.get("model", "gpt-4o-mini")
        self._temperature: float = self._params.get("temperature", 0.3)
        self._max_tokens: int = self._params.get("max_tokens", 800)
        self._system_prompt: str = self._params.get(
            "system_prompt", DEFAULT_SYSTEM_PROMPT
        )
        self._user_prompt_template: str = self._params.get(
            "user_prompt_template", DEFAULT_USER_PROMPT_TEMPLATE
        )

        # Rate limiting: minimum seconds between API calls
        self._min_interval: float = self._params.get("min_interval", 10.0)
        self._last_api_call: float = 0.0

        # Cached response for resilience
        self._last_response: Optional[Dict[str, Any]] = None
        self._last_response_time: float = 0.0
        self._cache_ttl: float = self._params.get("cache_ttl", 60.0)

        # OpenAI client (lazy initialized)
        self._client = None
        self._openai_available = False

        # Track whether we've logged initialization status
        self._init_logged = False

        # Store the latest market context for signal generation
        self._latest_context: Dict[str, Any] = {}

    def configure_openai(self, api_key: str, model: Optional[str] = None) -> None:
        """Configure or reconfigure the OpenAI client.

        Args:
            api_key: OpenAI API key
            model: Optional model override (e.g., 'gpt-4o', 'gpt-4o-mini')
        """
        self._api_key = api_key
        if model:
            self._model = model

        if not api_key:
            self._openai_available = False
            self._client = None
            if not self._init_logged:
                logger.info(
                    "OpenAIStrategy: No API key provided — will return neutral signals. "
                    "Set OPENAI_API_KEY environment variable to enable AI-powered signals."
                )
                self._init_logged = True
            return

        try:
            from openai import OpenAI

            self._client = OpenAI(api_key=api_key)
            self._openai_available = True
            if not self._init_logged:
                logger.info(
                    "OpenAIStrategy initialized: model=%s, key=%s...%s",
                    self._model,
                    api_key[:8],
                    api_key[-4:],
                )
                self._init_logged = True
        except Exception as e:
            self._openai_available = False
            self._client = None
            logger.warning(
                "OpenAIStrategy: Failed to initialize OpenAI client: %s. "
                "Will return neutral signals.",
                str(e),
            )
            self._init_logged = True

    def update_market_context(
        self,
        symbol: str,
        market_data: pd.DataFrame,
        features: pd.DataFrame,
        sentiment_data: Optional[Dict[str, Any]] = None,
        news_data: Optional[List[Dict[str, Any]]] = None,
        macro_data: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Update the stored market context for a symbol.

        This is called once per symbol per tick to accumulate context
        before the batched OpenAI API call.

        Args:
            symbol: Trading symbol (e.g., 'BTCUSDT')
            market_data: OHLCV DataFrame
            features: Feature DataFrame
            sentiment_data: Optional sentiment data for this symbol
            news_data: Optional recent news headlines
            macro_data: Optional macro-economic data
        """
        if market_data is None or market_data.empty:
            return

        close = market_data["close"].values
        last_idx = -1

        # Extract key technical indicators
        context: Dict[str, Any] = {
            "symbol": symbol,
            "price": float(close[last_idx]),
            "change_24h": float(
                close[last_idx] / close[max(0, last_idx - 24)] - 1
                if len(close) > 24
                else 0
            ),
            "volume_ratio": float(
                features.iloc[last_idx].get("volume_ratio_20", 1.0)
                if features is not None and not features.empty
                else 1.0
            ),
            "rsi_14": float(
                features.iloc[last_idx].get("rsi_14", 50)
                if features is not None and not features.empty
                else 50
            ),
            "volatility": float(
                features.iloc[last_idx].get("volatility", 0.02)
                if features is not None and not features.empty
                else 0.02
            ),
        }

        # Add Bollinger Band position if available
        if features is not None and not features.empty:
            bb_pos = features.iloc[last_idx].get("bb_position_20", None)
            if bb_pos is not None:
                context["bb_position"] = float(bb_pos)

            price_pos = features.iloc[last_idx].get("price_position_20", None)
            if price_pos is not None:
                context["price_position"] = float(price_pos)

            stoch_k = features.iloc[last_idx].get("stoch_k_14", None)
            if stoch_k is not None:
                context["stoch_k"] = float(stoch_k)

        # Add sentiment data if available
        if sentiment_data:
            context["sentiment_score"] = sentiment_data.get("score", 0.0)
            context["sentiment_label"] = sentiment_data.get("label", "neutral")
            context["fear_greed"] = sentiment_data.get("fear_greed_index", 50)

        # Add news headlines if available (limit to 3 most recent)
        if news_data and len(news_data) > 0:
            headlines = []
            for article in news_data[:3]:
                headlines.append(article.get("title", ""))
            context["news_headlines"] = headlines

        # Add macro data if available
        if macro_data:
            context["macro"] = macro_data

        # Store context keyed by base symbol (e.g., "BTC" from "BTCUSDT")
        base_symbol = symbol.replace("USDT", "").replace("BUSD", "")
        self._latest_context[base_symbol] = context

    def _build_market_context_string(self) -> str:
        """Build a formatted string of market context for the OpenAI prompt.

        Returns:
            Formatted string with all market context
        """
        if not self._latest_context:
            return "No market data available."

        lines = ["Current Market Context:", "=" * 40]
        for base_symbol, ctx in self._latest_context.items():
            lines.append(f"\n--- {base_symbol} ---")
            lines.append(f"Price: ${ctx.get('price', 0):,.2f}")
            lines.append(f"24h Change: {ctx.get('change_24h', 0)*100:+.2f}%")
            lines.append(f"RSI(14): {ctx.get('rsi_14', 50):.1f}")
            lines.append(f"Volatility: {ctx.get('volatility', 0)*100:.2f}%")
            lines.append(f"Volume Ratio: {ctx.get('volume_ratio', 1.0):.2f}x")

            bb_pos = ctx.get("bb_position")
            if bb_pos is not None:
                band_label = "lower" if bb_pos < 0.2 else "upper" if bb_pos > 0.8 else "middle"
                lines.append(f"Bollinger Position: {band_label} ({bb_pos:.2f})")

            price_pos = ctx.get("price_position")
            if price_pos is not None:
                lines.append(f"Price Position (20-period): {price_pos:.2f}")

            stoch_k = ctx.get("stoch_k")
            if stoch_k is not None:
                lines.append(f"Stochastic K(14): {stoch_k:.1f}")

            sentiment = ctx.get("sentiment_score")
            if sentiment is not None:
                label = ctx.get("sentiment_label", "neutral")
                fg = ctx.get("fear_greed", "N/A")
                lines.append(f"Social Sentiment: {sentiment:.2f} ({label})")
                lines.append(f"Fear & Greed Index: {fg}")

            headlines = ctx.get("news_headlines")
            if headlines:
                lines.append("Recent News Headlines:")
                for h in headlines:
                    lines.append(f"  - {h}")

            macro = ctx.get("macro")
            if macro:
                lines.append("Macro Conditions:")
                for key, val in macro.items():
                    lines.append(f"  {key}: {val}")

        return "\n".join(lines)

    async def _call_openai(self) -> Optional[Dict[str, Any]]:
        """Call the OpenAI API to get trading signals.

        Returns:
            Parsed JSON response dict, or None on failure
        """
        # Rate limiting
        now = time.time()
        if now - self._last_api_call < self._min_interval:
            # Use cached response if within rate limit
            if self._last_response and (now - self._last_response_time) < self._cache_ttl:
                return self._last_response
            return None

        if not self._openai_available or not self._client:
            return None

        # Build the market context string
        context_str = self._build_market_context_string()

        # Build the user prompt
        user_prompt = self._user_prompt_template.replace("{market_context}", context_str)

        try:
            # Run synchronous OpenAI call in thread pool to avoid blocking
            import asyncio

            response = await asyncio.get_event_loop().run_in_executor(
                None,
                self._sync_openai_call,
                user_prompt,
            )

            if response is None:
                return None

            # Parse and cache the response
            self._last_api_call = time.time()
            self._last_response = response
            self._last_response_time = time.time()

            logger.debug(
                "OpenAIStrategy: API call successful — %d assets analyzed",
                len(response.get("assets", {})),
            )
            return response

        except Exception as e:
            logger.warning(f"OpenAIStrategy: API call failed: {e}")
            self._last_api_call = time.time()  # Prevent tight retry loop
            return None

    def _sync_openai_call(self, user_prompt: str) -> Optional[Dict[str, Any]]:
        """Synchronous OpenAI API call (runs in thread pool).

        Args:
            user_prompt: The formatted user prompt

        Returns:
            Parsed JSON response, or None on failure
        """
        if not self._client:
            return None

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": self._system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=self._max_tokens,
                temperature=self._temperature,
                response_format={"type": "json_object"},
            )

            content = response.choices[0].message.content.strip()

            # Strip markdown code fences if present
            if content.startswith("```"):
                content = content.split("\n", 1)[-1]
                if content.endswith("```"):
                    content = content[:-3]
                content = content.strip()

            result = json.loads(content)

            # Validate required fields
            if "assets" not in result:
                logger.warning("OpenAIStrategy: Response missing 'assets' field")
                return None

            return result

        except json.JSONDecodeError as e:
            logger.warning(f"OpenAIStrategy: Failed to parse JSON response: {e}")
            return None
        except Exception as e:
            logger.warning(f"OpenAIStrategy: API error: {e}")
            return None

    def _get_cached_signal(self, symbol: str) -> Optional[Signal]:
        """Get a signal from the cached OpenAI response.

        Args:
            symbol: Trading symbol (e.g., 'BTCUSDT')

        Returns:
            Signal if cached data is available and fresh, else None
        """
        now = time.time()
        if (
            self._last_response is None
            or (now - self._last_response_time) > self._cache_ttl
        ):
            return None

        base_symbol = symbol.replace("USDT", "").replace("BUSD", "")
        assets = self._last_response.get("assets", {})
        asset_data = assets.get(base_symbol)

        if asset_data is None:
            return None

        direction = float(asset_data.get("direction", 0.0))
        confidence = float(asset_data.get("confidence", 0.0))

        # Clamp values
        direction = max(-1.0, min(1.0, direction))
        confidence = max(0.0, min(1.0, confidence))

        timestamp = int(time.time() * 1000)

        return Signal(
            strategy_name=self.name,
            timestamp=timestamp,
            symbol=symbol,
            direction=direction,
            confidence=confidence,
            expected_return=direction * confidence * 0.02,  # Scale to ~2% max expected return
            expected_risk=1.0 - confidence,  # Risk is inverse of confidence
            metadata={
                "source": "openai",
                "model": self._model,
                "reasoning": asset_data.get("reasoning", ""),
                "key_levels": asset_data.get("key_levels", {}),
                "market_regime": self._last_response.get("market_regime", "neutral"),
                "overall_bias": self._last_response.get("overall_bias", "neutral"),
                "cache_age_seconds": now - self._last_response_time,
            },
        )

    def generate_signal(self, market_data: pd.DataFrame, features: pd.DataFrame) -> Signal:
        """Generate a trading signal using OpenAI analysis.

        This method is called by the strategy selector for each symbol.
        It returns a cached signal from the last OpenAI API call, or a
        neutral signal if no cached data is available.

        Args:
            market_data: OHLCV DataFrame
            features: Feature DataFrame

        Returns:
            Signal with direction, confidence, and metadata
        """
        if market_data.empty:
            return Signal(
                strategy_name=self.name,
                timestamp=0,
                symbol=self._extract_symbol(market_data),
                direction=0,
                confidence=0.0,
            )

        symbol = self._extract_symbol(market_data)

        # Try to get cached OpenAI signal
        cached = self._get_cached_signal(symbol)
        if cached is not None:
            return cached

        # If OpenAI is not available or cache expired, return neutral signal
        timestamp = (
            market_data.index[-1].timestamp() * 1000
            if hasattr(market_data.index[-1], "timestamp")
            else int(time.time() * 1000)
        )

        return Signal(
            strategy_name=self.name,
            timestamp=int(timestamp),
            symbol=symbol,
            direction=0.0,
            confidence=0.0,
            expected_return=0.0,
            expected_risk=1.0,
            metadata={
                "source": "openai",
                "status": "unavailable" if not self._openai_available else "cache_expired",
                "openai_configured": self._openai_available,
            },
        )

    async def refresh_signals(
        self,
        symbols: List[str],
        market_data_map: Dict[str, pd.DataFrame],
        features_map: Dict[str, pd.DataFrame],
        sentiment_data: Optional[Dict[str, Any]] = None,
        news_data: Optional[List[Dict[str, Any]]] = None,
        macro_data: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Refresh OpenAI signals for all symbols in one batched API call.

        This should be called once per tick, before the strategy selector
        runs individual strategies. It collects context for all symbols,
        calls OpenAI once, and caches the result.

        Args:
            symbols: List of trading symbols
            market_data_map: Dict mapping symbol -> OHLCV DataFrame
            features_map: Dict mapping symbol -> Feature DataFrame
            sentiment_data: Optional overall sentiment data
            news_data: Optional recent news articles
            macro_data: Optional macro-economic data
        """
        # Update context for each symbol
        for symbol in symbols:
            md = market_data_map.get(symbol)
            ft = features_map.get(symbol)
            if md is not None:
                # Extract per-symbol sentiment if available
                sym_sentiment = None
                if sentiment_data:
                    base = symbol.replace("USDT", "").replace("BUSD", "")
                    assets = sentiment_data.get("assets", {})
                    sym_sentiment = assets.get(base, sentiment_data)

                self.update_market_context(
                    symbol=symbol,
                    market_data=md,
                    features=ft if ft is not None else pd.DataFrame(),
                    sentiment_data=sym_sentiment,
                    news_data=news_data,
                    macro_data=macro_data,
                )

        # Call OpenAI once for all symbols
        await self._call_openai()

    def get_requirements(self) -> Dict[str, Any]:
        """Return data and feature requirements.

        The OpenAI strategy is flexible and can work with minimal features,
        but benefits from having more context.

        Returns:
            Dict with feature requirements
        """
        return {
            "features": [
                "return_1",
                "return_5",
                "rsi_14",
                "volume_ratio_20",
                "volatility",
                "bb_position_20",
                "price_position_20",
                "stoch_k_14",
            ],
            "timeframes": ["1h"],
            "min_history": 20,
            "requires_openai": True,
            "requires_sentiment": True,
        }
