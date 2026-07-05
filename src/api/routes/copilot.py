"""
Copilot Routes
==============
REST API endpoints for the AI Trading Copilot.
Provides natural-language query answering and signal explanation.
"""

import logging
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, Path, Query, Request

from api.models.copilot import (
    CopilotExplainResponse,
    CopilotQueryRequest,
    CopilotQueryResponse,
    CopilotStatusResponse,
    FeatureAttributionResponse,
    PredictionExplanationResponse,
    RegimeContextResponse,
    SimilarSetupResponse,
)
from api.services.copilot_service import (
    answer_query,
    explain_signal,
    get_copilot_status,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_engine_components(request: Request) -> Dict[str, Any]:
    """Extract engine components from app state."""
    app = request.app
    return {
        "alpha_factory": getattr(app.state, "alpha_factory", None),
        "regime": getattr(app.state, "regime", None),
        "position_manager": getattr(app.state, "position_manager", None),
        "allocator": getattr(app.state, "allocator", None),
        "risk_engine": getattr(app.state, "risk_engine", None),
    }


def _get_positions(
    position_manager: Any,
) -> list:
    """Get current positions from position manager."""
    if position_manager is None:
        return []
    try:
        return position_manager.get_positions() or []
    except Exception:
        return []


def _get_portfolio(
    allocator: Any,
    position_manager: Any,
) -> Dict[str, Any]:
    """Get portfolio summary."""
    portfolio: Dict[str, Any] = {}
    if allocator:
        try:
            portfolio["total_equity"] = allocator.get_total_equity()
        except Exception:
            pass
    if position_manager:
        try:
            portfolio["total_unrealized_pnl"] = (
                position_manager.get_total_unrealized_pnl()
            )
            portfolio["exposure_pct"] = (
                position_manager.get_total_exposure_pct()
            )
        except Exception:
            pass
    return portfolio


def _get_risk_metrics(risk_engine: Any) -> Dict[str, Any]:
    """Get current risk metrics."""
    if risk_engine is None:
        return {}
    try:
        metrics = risk_engine.compute_risk_metrics()
        if metrics:
            return {
                "var_95": getattr(metrics, "var_95", 0.0),
                "max_drawdown": getattr(metrics, "max_drawdown", 0.0),
                "volatility": getattr(metrics, "volatility", 0.0),
                "sharpe_ratio": getattr(metrics, "sharpe_ratio", 0.0),
                "risk_level": getattr(metrics, "risk_level", "moderate"),
            }
    except Exception:
        pass
    return {}


@router.post("/ask", response_model=CopilotQueryResponse)
async def copilot_ask(
    request: Request,
    body: CopilotQueryRequest,
):
    """
    Ask the AI Trading Copilot a natural language question.

    Supports queries like:
    - "Why are we buying BTC?"
    - "What's the market outlook?"
    - "How is the portfolio doing?"
    - "What's our current risk?"
    - "Explain the ETH signal"
    - "Should I take profit on ETH?"

    When OPENAI_API_KEY is configured, responses are generated using
    GPT models for more natural, context-aware answers.
    """
    components = _get_engine_components(request)

    positions = _get_positions(components["position_manager"])
    portfolio = _get_portfolio(
        components["allocator"], components["position_manager"]
    )
    risk_metrics = _get_risk_metrics(components["risk_engine"])

    # Get OpenAI config from app state
    openai_api_key = getattr(request.app.state, "openai_api_key", None)
    openai_model = getattr(request.app.state, "openai_model", None)

    response = await answer_query(
        query=body.query,
        symbol=body.symbol,
        alpha_factory=components["alpha_factory"],
        regime=components["regime"],
        positions=positions,
        portfolio=portfolio,
        risk_metrics=risk_metrics,
        openai_api_key=openai_api_key,
        openai_model=openai_model,
    )

    return CopilotQueryResponse(
        query_type=response.query_type,
        natural_language=response.natural_language,
        supporting_data=response.supporting_data,
        confidence=response.confidence,
        recommendations=response.recommendations,
        timestamp=response.timestamp,
    )


@router.get("/explain/{symbol}", response_model=CopilotExplainResponse)
async def copilot_explain(
    request: Request,
    symbol: str = Path(..., description="Trading symbol to explain"),
):
    """
    Get a detailed explanation of the current trading signal for a symbol.

    Returns SHAP-like feature attributions showing which factors
    drove the signal, market regime context, and historical
    performance of similar setups.
    """
    components = _get_engine_components(request)

    explanation = explain_signal(
        symbol=symbol,
        alpha_factory=components["alpha_factory"],
        regime=components["regime"],
    )

    if explanation is None:
        from fastapi import HTTPException

        raise HTTPException(
            status_code=404,
            detail=f"No signal available for {symbol}",
        )

    # Convert to response model
    top_features = [
        FeatureAttributionResponse(
            feature_name=f.feature_name,
            importance=f.importance,
            direction=f.direction,
            category=f.category,
            description=f.description,
        )
        for f in explanation.top_features
    ]

    regime_context = None
    if explanation.regime_context:
        regime_context = RegimeContextResponse(
            regime=explanation.regime_context.get("regime"),
            confidence=explanation.regime_context.get("confidence"),
            stability=explanation.regime_context.get("stability"),
        )

    similar_setups = SimilarSetupResponse(
        n_similar=explanation.similar_setups.get("n_similar", 0),
        win_rate=explanation.similar_setups.get("win_rate"),
        avg_return=explanation.similar_setups.get("avg_return"),
    )

    explanation_response = PredictionExplanationResponse(
        symbol=explanation.symbol,
        signal=explanation.signal,
        signal_value=explanation.signal_value,
        confidence=explanation.confidence,
        expected_return=explanation.expected_return,
        timeframe=explanation.timeframe,
        top_features=top_features,
        regime_context=regime_context,
        similar_setups=similar_setups,
        timestamp=explanation.timestamp,
    )

    return CopilotExplainResponse(explanation=explanation_response)


@router.get("/status", response_model=CopilotStatusResponse)
async def copilot_status(
    request: Request,
):
    """Get the status of the AI Trading Copilot engine."""
    components = _get_engine_components(request)
    openai_api_key = getattr(request.app.state, "openai_api_key", None)
    openai_model = getattr(request.app.state, "openai_model", None)
    status = get_copilot_status(
        alpha_factory=components["alpha_factory"],
        openai_api_key=openai_api_key,
        openai_model=openai_model,
    )

    return CopilotStatusResponse(
        total_responses=status.get("total_responses", 0),
        has_alpha_factory=status.get("has_alpha_factory", False),
        explanation_engine_status=status.get(
            "explanation_engine_status", {}
        ),
        openai_available=status.get("openai_available", False),
        openai_model=status.get("openai_model"),
    )
