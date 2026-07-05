"""
OpenAI Copilot
==============
OpenAI-powered wrapper around the CopilotEngine. Uses GPT models to generate
natural-language responses with market context, replacing template-based responses
while keeping the signal analysis and query classification logic.

Architecture:
- OpenAICopilot wraps CopilotEngine and intercepts answer_query()
- Builds a rich system prompt with market context (positions, portfolio, risk, signals)
- Calls OpenAI chat completions API for natural language generation
- Falls back to template-based responses if OpenAI is unavailable
- Preserves all supporting_data, confidence, and recommendations from the engine
"""

import asyncio
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from copilot.copilot_engine import CopilotEngine, CopilotResponse
from copilot.query_analyzer import QueryType

logger = logging.getLogger(__name__)

# Default system prompt for the AI Trading Copilot
SYSTEM_PROMPT = """You are an expert AI Trading Copilot for a quantitative cryptocurrency trading system. 
Your role is to provide clear, actionable insights to traders based on real-time market data, 
portfolio state, and trading signals.

Guidelines:
1. Be concise but informative — traders need quick, actionable answers
2. Use specific numbers and data points when available
3. Explain the reasoning behind signals and recommendations
4. Acknowledge uncertainty when data is limited
5. Use professional trading terminology appropriately
6. Keep responses under 300 words unless detailed analysis is requested
7. Format complex information with bullet points for readability
8. Always consider risk management in your recommendations

You have access to:
- Trading signals and factor analysis
- Portfolio positions and P&L
- Risk metrics (VaR, drawdown, volatility)
- Market regime information
- Alternative data (on-chain metrics, whale tracking, news sentiment)
- Economic calendar events

Respond in a helpful, professional tone. If you don't have enough information to answer 
confidently, say so and suggest what data would help."""


@dataclass
class OpenAIConfig:
    """Configuration for the OpenAI copilot integration."""
    api_key: str = ""
    model: str = "gpt-4o-mini"
    max_tokens: int = 1024
    temperature: float = 0.7
    timeout: int = 30


class OpenAICopilot:
    """
    OpenAI-powered wrapper around CopilotEngine.

    Uses GPT models to generate natural-language responses with full market context,
    while preserving the existing signal analysis, query classification, and
    supporting data logic from CopilotEngine.
    """

    def __init__(
        self,
        engine: CopilotEngine,
        config: Optional[OpenAIConfig] = None,
    ):
        """
        Initialize the OpenAI copilot.

        Args:
            engine: The underlying CopilotEngine instance
            config: OpenAI configuration (api_key, model, etc.)
        """
        self._engine = engine
        self._config = config or OpenAIConfig()
        self._client: Optional[Any] = None
        self._initialized = False

        # Track whether OpenAI is available
        self._openai_available = bool(self._config.api_key)

        if self._openai_available:
            try:
                from openai import OpenAI
                import httpx

                # Use custom httpx client with retries and longer connect timeout
                # to work around Windows DNS / network connectivity issues
                transport = httpx.HTTPTransport(retries=2)
                http_client = httpx.Client(
                    transport=transport,
                    timeout=httpx.Timeout(self._config.timeout, connect=15.0),
                )
                self._client = OpenAI(
                    api_key=self._config.api_key,
                    timeout=self._config.timeout,
                    http_client=http_client,
                )
                self._initialized = True
                logger.info(
                    "OpenAI copilot initialized with model %s",
                    self._config.model,
                )
            except Exception as e:
                logger.warning(
                    "Failed to initialize OpenAI client: %s. "
                    "Falling back to template-based responses.",
                    str(e),
                )
                self._openai_available = False

    async def answer_query(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> CopilotResponse:
        """
        Answer a user query using OpenAI for natural language generation.

        First gets the structured response from CopilotEngine (with signal analysis,
        supporting data, recommendations), then enhances the natural_language field
        using OpenAI if available.

        Args:
            query: The user's natural-language query
            context: Optional context including portfolio state, positions, etc.

        Returns:
            A CopilotResponse with AI-generated natural language
        """
        # Get the structured response from the underlying engine
        response = self._engine.answer_query(query, context)

        # If OpenAI is available, enhance the natural language
        if self._openai_available and self._client:
            try:
                # Run synchronous OpenAI call in thread pool to avoid
                # httpx connection issues inside async event loop
                enhanced_nl = await asyncio.to_thread(
                    self._generate_response, query, response, context or {}
                )
                if enhanced_nl:
                    response.natural_language = enhanced_nl
            except Exception as e:
                logger.warning(
                    "OpenAI generation failed, using template response: %s (%s)",
                    str(e),
                    type(e).__name__,
                )

        return response

    def _generate_response(
        self,
        query: str,
        response: CopilotResponse,
        context: Dict[str, Any],
    ) -> Optional[str]:
        """
        Generate a natural-language response using OpenAI.
        This is a synchronous method meant to be run in a thread pool
        to avoid httpx connection issues inside the async event loop.

        Args:
            query: The original user query
            response: The structured response from CopilotEngine
            context: Full market context

        Returns:
            AI-generated natural language string, or None if generation fails
        """
        # Build the user message with context
        user_message = self._build_user_message(query, response, context)

        try:
            completion = self._client.chat.completions.create(
                model=self._config.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                max_tokens=self._config.max_tokens,
                temperature=self._config.temperature,
            )

            generated = completion.choices[0].message.content
            if generated:
                return generated.strip()

        except Exception as e:
            logger.error("OpenAI API call failed: %s (%s)", str(e), type(e).__name__)

        return None

    def _build_user_message(
        self,
        query: str,
        response: CopilotResponse,
        context: Dict[str, Any],
    ) -> str:
        """
        Build a detailed user message with full context for the AI.

        Args:
            query: The original user query
            response: The structured response from CopilotEngine
            context: Full market context

        Returns:
            A formatted string with all context for the AI
        """
        parts = [f"User Query: {query}"]
        parts.append(f"Query Type: {response.query_type}")

        # Add supporting data context
        sd = response.supporting_data

        # Signal/explanation context
        if "symbol" in sd:
            parts.append(f"Symbol: {sd['symbol']}")
        if "signal" in sd:
            parts.append(f"Signal: {sd['signal']}")
        if "signal_value" in sd:
            parts.append(f"Signal Value: {sd['signal_value']:+.3f}")
        if "confidence" in sd:
            parts.append(f"Confidence: {sd['confidence']:.0%}")

        # Feature attributions
        if "top_features" in sd and sd["top_features"]:
            parts.append("\nTop Contributing Factors:")
            for i, feat in enumerate(sd["top_features"][:5], 1):
                direction = feat.get("direction", "neutral")
                parts.append(
                    f"  {i}. {feat.get('description', '?')}: "
                    f"{feat.get('importance', 0):+.3f} ({direction})"
                )

        # Regime context
        if "regime_context" in sd and sd["regime_context"]:
            rc = sd["regime_context"]
            parts.append(
                f"\nMarket Regime: {rc.get('regime', 'unknown')} "
                f"(stability: {rc.get('stability', 0.5):.0%})"
            )

        # Similar setups
        if "similar_setups" in sd and sd["similar_setups"]:
            ss = sd["similar_setups"]
            n = ss.get("n_similar", 0)
            if n > 0:
                parts.append(
                    f"\nHistorical Similar Setups: {n} found, "
                    f"win rate: {ss.get('win_rate', 0):.0%}"
                )

        # Portfolio context
        portfolio = context.get("portfolio", {})
        if portfolio:
            parts.append("\nPortfolio State:")
            if "total_equity" in portfolio:
                parts.append(f"  Total Equity: ${portfolio['total_equity']:,.2f}")
            if "total_unrealized_pnl" in portfolio:
                parts.append(f"  Unrealized P&L: ${portfolio['total_unrealized_pnl']:+,.2f}")
            if "exposure_pct" in portfolio:
                parts.append(f"  Exposure: {portfolio['exposure_pct']:.0%}")

        # Positions context
        positions = context.get("positions", [])
        if positions:
            parts.append(f"\nActive Positions ({len(positions)}):")
            for p in positions[:10]:
                symbol = p.get("symbol", "?")
                pnl = p.get("unrealized_pnl", 0)
                parts.append(f"  {symbol}: P&L {pnl:+,.2f}")

        # Risk metrics
        risk = context.get("risk_metrics", {})
        if risk:
            parts.append("\nRisk Metrics:")
            if "var_95" in risk:
                parts.append(f"  VaR(95%): {risk['var_95']:.2%}")
            if "max_drawdown" in risk:
                parts.append(f"  Max Drawdown: {risk['max_drawdown']:.2%}")
            if "volatility" in risk:
                parts.append(f"  Volatility: {risk['volatility']:.2%}")
            if "risk_level" in risk:
                parts.append(f"  Risk Level: {risk['risk_level']}")

        # Regime context from context dict
        regime = context.get("regime", {})
        if regime and "regime" not in sd:
            parts.append(
                f"\nMarket Regime: {regime.get('regime', 'unknown')} "
                f"(stability: {regime.get('stability', 0.5):.0%})"
            )

        # Alternative data context
        alt_data = context.get("alternative_data", {})
        if alt_data:
            parts.append("\nAlternative Data Signals:")
            if "whale_alerts" in alt_data:
                alerts = alt_data["whale_alerts"]
                parts.append(f"  Whale Alerts: {len(alerts) if isinstance(alerts, list) else alerts}")
            if "sentiment" in alt_data:
                parts.append(f"  Market Sentiment: {alt_data['sentiment']}")
            if "onchain" in alt_data:
                parts.append(f"  On-Chain Signals: Present")

        # Engine recommendations
        if response.recommendations:
            parts.append("\nSystem Recommendations:")
            for r in response.recommendations:
                parts.append(f"  • {r}")

        parts.append(
            "\n\nProvide a clear, professional response to the user's query "
            "using the above context. Be specific with numbers and data. "
            "If the data shows a signal, explain what's driving it. "
            "If there are risks, highlight them."
        )

        return "\n".join(parts)

    def get_status(self) -> Dict[str, Any]:
        """Get the status of the OpenAI copilot."""
        status = self._engine.get_status()
        status["openai_available"] = self._openai_available
        status["openai_model"] = self._config.model if self._openai_available else None
        status["openai_initialized"] = self._initialized
        return status

    def set_openai_config(self, config: OpenAIConfig) -> None:
        """Update the OpenAI configuration and reinitialize the client."""
        self._config = config
        self._openai_available = bool(config.api_key)

        if self._openai_available:
            try:
                from openai import OpenAI
                self._client = OpenAI(
                    api_key=config.api_key,
                    timeout=config.timeout,
                )
                self._initialized = True
                logger.info("OpenAI client reinitialized with model %s", config.model)
            except Exception as e:
                logger.warning("Failed to reinitialize OpenAI client: %s", str(e))
                self._openai_available = False
        else:
            self._client = None
            self._initialized = False

    @property
    def engine(self) -> CopilotEngine:
        """Get the underlying CopilotEngine instance."""
        return self._engine
