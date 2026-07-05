"""
Public REST API Routes
======================
Public-facing API endpoints for external integrations.
Provides read-only access to signals, whale alerts, news,
and portfolio health without authentication.
"""

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query, Request

from api.models.news import (
    AggregateSentimentResponse,
    MarketImpactResponse,
    NewsItemResponse,
)
from api.models.whale import (
    ExchangeFlowResponse,
    WhaleAlertResponse,
    WhaleSummaryResponse,
)
from api.models.health_score import PortfolioHealthResponse
from api.services.news_service import (
    get_aggregate_sentiment,
    get_headlines,
    get_impact,
)
from api.services.whale_service import (
    get_exchange_flows,
    get_stablecoin_ratio,
    get_whale_alerts,
    get_whale_summary,
)
from api.services.health_score_service import compute_health_score

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_engine_components(request: Request) -> Dict[str, Any]:
    """Extract engine components from app state."""
    app = request.app
    return {
        "allocator": getattr(app.state, "allocator", None),
        "position_manager": getattr(app.state, "position_manager", None),
        "risk_engine": getattr(app.state, "risk_engine", None),
    }


@router.get("/signals/{symbol}")
async def public_signal(
    request: Request,
    symbol: str,
):
    """
    Get the latest trading signal for a symbol.

    Public endpoint - returns simplified signal data.
    """
    app = request.app
    alpha_factory = getattr(app.state, "alpha_factory", None)

    if alpha_factory is None:
        raise HTTPException(
            status_code=503,
            detail="Alpha factory not available",
        )

    try:
        signals = alpha_factory.generate_signals([symbol])
        signal = signals.get(symbol) if signals else None
        if signal is None:
            raise HTTPException(
                status_code=404,
                detail=f"No signal available for {symbol}",
            )
        return signal.to_dict() if hasattr(signal, "to_dict") else signal
    except Exception as e:
        logger.error(f"Error fetching signal for {symbol}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error fetching signal: {str(e)}",
        )


@router.get("/whale/alerts", response_model=list[WhaleAlertResponse])
async def public_whale_alerts(
    request: Request,
    limit: int = Query(10, ge=1, le=100),
    min_amount: Optional[float] = Query(
        None, ge=100000, description="Minimum USD amount"
    ),
):
    """Get recent whale alerts (public)."""
    alerts = get_whale_alerts(limit=limit, min_amount=min_amount)
    return [WhaleAlertResponse(**a) for a in alerts]


@router.get("/whale/summary", response_model=WhaleSummaryResponse)
async def public_whale_summary(request: Request):
    """Get whale activity summary (public)."""
    summary = get_whale_summary()
    return WhaleSummaryResponse(**summary)


@router.get("/whale/exchange-flows", response_model=ExchangeFlowResponse)
async def public_exchange_flows(
    request: Request,
    chain: Optional[str] = Query(None, description="Filter by chain"),
    days: int = Query(7, ge=1, le=30),
):
    """Get exchange flow data (public)."""
    flows = get_exchange_flows(chain=chain, days=days)
    return ExchangeFlowResponse(**flows)


@router.get("/whale/stablecoin-ratio")
async def public_stablecoin_ratio(request: Request):
    """Get stablecoin ratio (public)."""
    ratio = get_stablecoin_ratio()
    return {"stablecoin_ratio": ratio}


@router.get("/news/headlines", response_model=list[NewsItemResponse])
async def public_news_headlines(
    request: Request,
    symbol: Optional[str] = Query(None),
    limit: int = Query(10, ge=1, le=100),
):
    """Get recent news headlines (public)."""
    items = get_headlines(symbol=symbol, limit=limit)
    return [NewsItemResponse(**item) for item in items]


@router.get("/news/impact", response_model=list[MarketImpactResponse])
async def public_news_impact(
    request: Request,
    symbol: Optional[str] = Query(None),
    limit: int = Query(10, ge=1, le=100),
):
    """Get market impact scores (public)."""
    scores = get_impact(symbol=symbol, limit=limit)
    return [MarketImpactResponse(**score) for score in scores]


@router.get("/news/sentiment", response_model=AggregateSentimentResponse)
async def public_news_sentiment(
    request: Request,
    symbol: Optional[str] = Query(None),
    hours: int = Query(24, ge=1, le=168),
):
    """Get aggregate news sentiment (public)."""
    sentiment = get_aggregate_sentiment(symbol=symbol, hours=hours)
    return AggregateSentimentResponse(**sentiment)


@router.get("/health", response_model=PortfolioHealthResponse)
async def public_portfolio_health(request: Request):
    """Get portfolio health score (public)."""
    components = _get_engine_components(request)

    portfolio_value = 0.0
    positions: List[Dict[str, Any]] = []
    risk_metrics: Dict[str, Any] = {}

    if components["allocator"]:
        try:
            portfolio_value = components["allocator"].get_total_equity() or 0.0
        except Exception:
            pass

    if components["position_manager"]:
        try:
            positions = components["position_manager"].get_positions() or []
        except Exception:
            pass

    if components["risk_engine"]:
        try:
            metrics = components["risk_engine"].compute_risk_metrics()
            if metrics:
                risk_metrics = {
                    "var_95": getattr(metrics, "var_95", None),
                    "max_drawdown": getattr(metrics, "max_drawdown", None),
                    "volatility": getattr(metrics, "volatility", None),
                }
        except Exception:
            pass

    result = compute_health_score(
        portfolio_value=portfolio_value,
        positions=positions,
        risk_metrics=risk_metrics,
    )

    return PortfolioHealthResponse(
        composite_score=result.composite_score,
        dimensions=[
            {
                "name": d.name,
                "score": d.score,
                "weight": d.weight,
                "details": d.details,
                "warnings": d.warnings,
            }
            for d in result.dimensions
        ],
        rating=result.rating,
        top_concerns=result.top_concerns,
        recommendations=result.recommendations,
        timestamp=result.timestamp,
    )
