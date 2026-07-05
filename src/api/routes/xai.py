"""
Explainable AI (XAI) Routes
===========================
REST API endpoints for model explainability — feature attribution,
prediction explanations, SHAP values, and model interpretability.

Phase 2: Professional Trading
"""

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Request

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_explanation_engine(request: Request) -> Any:
    """Extract ExplanationEngine from app state."""
    return getattr(request.app.state, "explanation_engine", None)


@router.get("/xai/explanations")
async def get_explanations(
    request: Request,
    symbol: Optional[str] = None,
    limit: Optional[int] = 10,
):
    """Get prediction explanations with feature attribution."""
    engine = _get_explanation_engine(request)
    if engine is None:
        return {"explanations": [], "total": 0}

    try:
        if hasattr(engine, 'get_recent_explanations'):
            explanations = engine.get_recent_explanations(limit=limit, symbol=symbol)
        else:
            explanations = []

        return {
            "explanations": [
                {
                    "symbol": e.get("symbol", "unknown"),
                    "signal": e.get("signal", "hold"),
                    "confidence": e.get("confidence", 0),
                    "factors": e.get("factors", []),
                    "top_contributors": e.get("top_contributors", []),
                    "summary": e.get("summary", ""),
                    "timestamp": e.get("timestamp", ""),
                }
                for e in explanations
            ],
            "total": len(explanations),
        }
    except Exception as ex:
        logger.error(f"Error getting explanations: {ex}")
        return {"error": str(ex)}, 500


@router.get("/xai/feature-importance")
async def get_feature_importance(
    request: Request,
    strategy: Optional[str] = None,
    top_n: Optional[int] = 20,
):
    """Get global feature importance scores across all strategies."""
    engine = _get_explanation_engine(request)
    if engine is None:
        return {"features": [], "total": 0}

    try:
        if hasattr(engine, 'get_feature_importance'):
            features = engine.get_feature_importance(strategy=strategy, top_n=top_n)
        else:
            features = []

        return {
            "features": [
                {
                    "name": f.get("name", "unknown"),
                    "importance": f.get("importance", 0),
                    "category": f.get("category", "other"),
                    "description": f.get("description", ""),
                    "direction": f.get("direction", "neutral"),
                    "strategy": f.get("strategy", "all"),
                }
                for f in features
            ],
            "total": len(features),
        }
    except Exception as ex:
        logger.error(f"Error getting feature importance: {ex}")
        return {"error": str(ex)}, 500


@router.get("/xai/factors")
async def get_factor_catalog(request: Request):
    """Get the catalog of all available factors with descriptions."""
    engine = _get_explanation_engine(request)
    if engine is None:
        return {"factors": [], "total": 0}

    try:
        if hasattr(engine, 'get_factor_catalog'):
            factors = engine.get_factor_catalog()
        else:
            factors = []

        return {
            "factors": [
                {
                    "name": f.get("name", "unknown"),
                    "category": f.get("category", "other"),
                    "description": f.get("description", ""),
                    "is_active": f.get("is_active", True),
                }
                for f in factors
            ],
            "total": len(factors),
        }
    except Exception as ex:
        logger.error(f"Error getting factor catalog: {ex}")
        return {"error": str(ex)}, 500


@router.post("/xai/explain-signal")
async def explain_signal(request: Request):
    """Get an explanation for a specific trading signal."""
    try:
        body = await request.json()
    except Exception:
        return {"error": "Invalid request body"}, 400

    engine = _get_explanation_engine(request)
    if engine is None:
        return {"error": "Explanation engine not initialized"}, 503

    symbol = body.get("symbol", "BTC/USDT")
    signal = body.get("signal", "buy")
    confidence = float(body.get("confidence", 0.5))

    try:
        if hasattr(engine, 'explain_signal'):
            explanation = engine.explain_signal(
                symbol=symbol,
                signal=signal,
                confidence=confidence,
            )
        else:
            explanation = {
                "symbol": symbol,
                "signal": signal,
                "confidence": confidence,
                "summary": f"Signal explanation not available for {symbol}",
                "factors": [],
            }

        return {"explanation": explanation}
    except Exception as ex:
        logger.error(f"Error explaining signal: {ex}")
        return {"error": str(ex)}, 500


@router.get("/xai/status")
async def get_xai_status(request: Request):
    """Get XAI engine status."""
    engine = _get_explanation_engine(request)
    if engine is None:
        return {"status": "not_initialized"}

    try:
        if hasattr(engine, 'get_status'):
            status = engine.get_status()
        else:
            status = {"active": True}
        return {"status": "active", **status}
    except Exception as ex:
        return {"status": "error", "error": str(ex)}
