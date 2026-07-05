"""
Whale API Models
================
Pydantic models for the Whale Tracking API endpoints.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class WhaleAlertResponse(BaseModel):
    """A detected whale transaction alert."""

    transaction_hash: str = Field(..., description="Transaction hash")
    chain: str = Field(..., description="Blockchain name")
    from_address: str = Field(..., description="Sender address")
    to_address: str = Field(..., description="Receiver address")
    amount_usd: float = Field(..., description="Transaction amount in USD")
    token: str = Field(..., description="Token symbol")
    timestamp: datetime = Field(..., description="Transaction timestamp")
    alert_type: str = Field(..., description="Alert type")
    description: str = Field("", description="Human-readable description")


class WhaleSummaryResponse(BaseModel):
    """Aggregated whale activity summary."""

    total_whale_txns_24h: int = Field(
        0, description="Total whale transactions in 24h"
    )
    total_volume_usd_24h: float = Field(
        0, description="Total volume in 24h"
    )
    net_exchange_flow: float = Field(
        0, description="Net exchange flow (positive = bearish)"
    )
    largest_txns: List[WhaleAlertResponse] = Field(
        default_factory=list, description="Largest transactions"
    )
    stablecoin_minting: Dict[str, float] = Field(
        default_factory=dict, description="Stablecoin minting volumes"
    )
    risk_signal: str = Field(
        "neutral", description="Risk signal (bullish/neutral/bearish)"
    )
    exchange_flow_breakdown: Dict[str, float] = Field(
        default_factory=dict, description="Exchange flow by chain/type"
    )


class ExchangeFlowResponse(BaseModel):
    """Exchange flow data."""

    chain: str = Field("all", description="Chain filter")
    period_days: int = Field(7, description="Lookback period")
    inflow_volume_usd: float = Field(0, description="Inflow volume")
    outflow_volume_usd: float = Field(0, description="Outflow volume")
    net_flow_usd: float = Field(0, description="Net flow")
    inflow_count: int = Field(0, description="Number of inflows")
    outflow_count: int = Field(0, description="Number of outflows")
    risk_signal: str = Field(
        "neutral", description="Risk signal based on flows"
    )


class WhaleStatusResponse(BaseModel):
    """Whale tracker status."""

    total_alerts: int = Field(0, description="Total alerts tracked")
    min_whale_amount: float = Field(
        1000000, description="Minimum whale amount in USD"
    )
    has_collector: bool = Field(
        False, description="Whether on-chain collector is connected"
    )
