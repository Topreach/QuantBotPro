"""
Copilot API Models
==================
Pydantic models for the AI Trading Copilot API endpoints.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class FeatureAttributionResponse(BaseModel):
    """A single factor's contribution to a trading signal."""

    feature_name: str = Field(..., description="Name of the factor")
    importance: float = Field(..., description="SHAP-like importance value")
    direction: str = Field(..., description="bullish or bearish")
    category: str = Field(..., description="Factor category")
    description: str = Field(..., description="Human-readable description")


class SimilarSetupResponse(BaseModel):
    """Historical similar setup information."""

    n_similar: int = Field(0, description="Number of similar historical setups")
    win_rate: Optional[float] = Field(None, description="Historical win rate")
    avg_return: Optional[float] = Field(None, description="Average return")


class RegimeContextResponse(BaseModel):
    """Market regime context."""

    regime: Optional[str] = Field(None, description="Current market regime")
    confidence: Optional[float] = Field(None, description="Regime confidence")
    stability: Optional[float] = Field(None, description="Regime stability")


class PredictionExplanationResponse(BaseModel):
    """Complete explanation for a trading signal."""

    symbol: str = Field(..., description="Trading symbol")
    signal: str = Field(..., description="Signal label (strong_buy, buy, etc.)")
    signal_value: float = Field(..., description="Raw signal value (-1 to +1)")
    confidence: float = Field(..., description="Signal confidence (0 to 1)")
    expected_return: Optional[float] = Field(None, description="Expected return")
    timeframe: str = Field(..., description="Expected timeframe")
    top_features: List[FeatureAttributionResponse] = Field(
        default_factory=list, description="Top contributing factors"
    )
    regime_context: Optional[RegimeContextResponse] = Field(
        None, description="Market regime context"
    )
    similar_setups: SimilarSetupResponse = Field(
        default_factory=SimilarSetupResponse,
        description="Historical similar setups",
    )
    timestamp: datetime = Field(..., description="Explanation timestamp")


class CopilotQueryRequest(BaseModel):
    """Request body for the copilot ask endpoint."""

    query: str = Field(..., description="Natural language query", min_length=1)
    symbol: Optional[str] = Field(
        None, description="Optional symbol context"
    )


class CopilotQueryResponse(BaseModel):
    """Response from the AI Trading Copilot."""

    query_type: str = Field(..., description="Type of query classified")
    natural_language: str = Field(
        ..., description="Human-readable explanation"
    )
    supporting_data: Dict[str, Any] = Field(
        default_factory=dict, description="Structured supporting data"
    )
    confidence: float = Field(..., description="Response confidence")
    recommendations: List[str] = Field(
        default_factory=list, description="Actionable recommendations"
    )
    timestamp: datetime = Field(
        default_factory=datetime.utcnow, description="Response timestamp"
    )


class CopilotExplainResponse(BaseModel):
    """Response for the explain endpoint."""

    explanation: PredictionExplanationResponse = Field(
        ..., description="Signal explanation"
    )


class CopilotStatusResponse(BaseModel):
    """Copilot engine status."""

    total_responses: int = Field(0, description="Total responses generated")
    has_alpha_factory: bool = Field(
        False, description="Whether AlphaFactory is connected"
    )
    explanation_engine_status: Dict[str, Any] = Field(
        default_factory=dict, description="Explanation engine status"
    )
    openai_available: bool = Field(
        False, description="Whether OpenAI is configured and available"
    )
    openai_model: Optional[str] = Field(
        None, description="OpenAI model in use (e.g., gpt-4o-mini)"
    )
