"""
Copilot Service
===============
Business logic layer connecting the copilot engine to the API.
Extracts context from app state and routes queries to the engine.
Supports OpenAI-powered responses when configured.
"""

import logging
from typing import Any, Dict, List, Optional

from alpha_research.alpha_factory import AlphaFactory
from copilot.copilot_engine import CopilotEngine, CopilotResponse
from copilot.explanation_engine import ExplanationEngine, PredictionExplanation
from copilot.openai_copilot import OpenAIConfig, OpenAICopilot

logger = logging.getLogger(__name__)

# Global OpenAI copilot instance
_openai_copilot: Optional[OpenAICopilot] = None


def get_copilot_engine(
    alpha_factory: Optional[AlphaFactory] = None,
    openai_api_key: Optional[str] = None,
    openai_model: Optional[str] = None,
) -> CopilotEngine:
    """Get or create the copilot engine singleton."""
    explanation_engine = ExplanationEngine(alpha_factory)
    return CopilotEngine(
        alpha_factory=alpha_factory,
        explanation_engine=explanation_engine,
    )


def get_openai_copilot(
    alpha_factory: Optional[AlphaFactory] = None,
    openai_api_key: Optional[str] = None,
    openai_model: Optional[str] = None,
) -> OpenAICopilot:
    """
    Get or create the OpenAI-powered copilot singleton.

    Args:
        alpha_factory: Optional AlphaFactory for signal data
        openai_api_key: OpenAI API key (from config or env)
        openai_model: OpenAI model name (default: gpt-4o-mini)

    Returns:
        An OpenAICopilot instance
    """
    global _openai_copilot

    if _openai_copilot is None:
        engine = get_copilot_engine(alpha_factory)
        config = OpenAIConfig(
            api_key=openai_api_key or "",
            model=openai_model or "gpt-4o-mini",
        )
        _openai_copilot = OpenAICopilot(engine, config)
        logger.info(
            "OpenAI copilot created (model=%s, available=%s)",
            config.model,
            bool(openai_api_key),
        )
    elif openai_api_key and _openai_copilot:
        # Update config if API key changed
        current_config = OpenAIConfig(
            api_key=openai_api_key,
            model=openai_model or "gpt-4o-mini",
        )
        _openai_copilot.set_openai_config(current_config)

    return _openai_copilot


async def answer_query(
    query: str,
    symbol: Optional[str] = None,
    alpha_factory: Optional[AlphaFactory] = None,
    regime: Optional[Dict[str, Any]] = None,
    positions: Optional[List[Dict[str, Any]]] = None,
    portfolio: Optional[Dict[str, Any]] = None,
    risk_metrics: Optional[Dict[str, Any]] = None,
    alternative_data: Optional[Dict[str, Any]] = None,
    openai_api_key: Optional[str] = None,
    openai_model: Optional[str] = None,
) -> CopilotResponse:
    """
    Answer a user query using the copilot engine with optional OpenAI enhancement.

    Args:
        query: The user's natural language query
        symbol: Optional symbol context
        alpha_factory: The alpha factory for signal data
        regime: Current market regime context
        positions: Current positions list
        portfolio: Portfolio summary data
        risk_metrics: Current risk metrics
        alternative_data: Alternative data context
        openai_api_key: OpenAI API key for AI-powered responses
        openai_model: OpenAI model name

    Returns:
        A CopilotResponse with natural language explanation
    """
    # Build context dict
    context: Dict[str, Any] = {
        "regime": regime or {},
        "positions": positions or [],
        "portfolio": portfolio or {},
        "risk_metrics": risk_metrics or {},
        "alternative_data": alternative_data or {},
    }

    # If symbol provided, prepend to query for context
    if symbol and symbol not in query:
        context["default_symbol"] = symbol

    # Use OpenAI copilot if API key is available
    if openai_api_key:
        try:
            copilot = get_openai_copilot(
                alpha_factory=alpha_factory,
                openai_api_key=openai_api_key,
                openai_model=openai_model,
            )
            return await copilot.answer_query(query, context)
        except Exception as e:
            logger.warning(
                "OpenAI copilot failed, falling back to template engine: %s",
                str(e),
            )

    # Fall back to template-based engine
    engine = get_copilot_engine(alpha_factory)
    return engine.answer_query(query, context)


def explain_signal(
    symbol: str,
    alpha_factory: Optional[AlphaFactory] = None,
    alternative_data: Optional[Dict[str, Any]] = None,
    regime: Optional[Dict[str, Any]] = None,
) -> Optional[PredictionExplanation]:
    """
    Generate a detailed explanation for a trading signal.

    Args:
        symbol: The trading symbol to explain
        alpha_factory: The alpha factory for signal data
        alternative_data: Optional alternative data context
        regime: Optional regime context

    Returns:
        PredictionExplanation or None if no signal available
    """
    if not alpha_factory:
        logger.warning("AlphaFactory not available for explanation")
        return None

    engine = ExplanationEngine(alpha_factory)
    return engine.explain_from_factory(
        symbol,
        alternative_data=alternative_data,
        regime=regime,
    )


def get_copilot_status(
    alpha_factory: Optional[AlphaFactory] = None,
    openai_api_key: Optional[str] = None,
    openai_model: Optional[str] = None,
) -> Dict[str, Any]:
    """Get the status of the copilot engine."""
    # Check if OpenAI copilot is initialized
    if _openai_copilot is not None:
        return _openai_copilot.get_status()

    # Fall back to template engine status
    engine = get_copilot_engine(alpha_factory)
    status = engine.get_status()
    status["openai_available"] = bool(openai_api_key)
    status["openai_model"] = openai_model
    status["openai_initialized"] = False
    return status
