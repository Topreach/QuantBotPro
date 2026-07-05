"""
Whale Routes
============
REST API endpoints for the Whale Tracking Dashboard.
Provides whale alerts, exchange flow analysis, and stablecoin monitoring.
"""

import logging
from typing import Any, Dict, Optional

from fastapi import APIRouter, Path, Query, Request

from api.models.whale import (
    ExchangeFlowResponse,
    WhaleAlertResponse,
    WhaleStatusResponse,
    WhaleSummaryResponse,
)
from api.services.whale_service import (
    get_exchange_flows,
    get_stablecoin_ratio,
    get_whale_alerts,
    get_whale_status,
    get_whale_summary,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_components(request: Request) -> Dict[str, Any]:
    """Extract whale-related components from app state."""
    app = request.app
    return {
        "onchain_collector": getattr(
            app.state, "onchain_collector", None
        ),
    }


@router.get("/alerts", response_model=list[WhaleAlertResponse])
async def whale_alerts(
    request: Request,
    limit: int = Query(20, description="Maximum number of alerts"),
    min_amount: Optional[float] = Query(
        None, description="Minimum transaction amount in USD"
    ),
    alert_type: Optional[str] = Query(
        None, description="Filter by alert type"
    ),
):
    """
    Get whale transaction alerts.

    Returns detected whale transactions with optional filtering
    by amount and alert type.
    """
    components = _get_components(request)
    alerts = get_whale_alerts(
        onchain_collector=components["onchain_collector"],
        limit=limit,
        min_amount=min_amount,
        alert_type=alert_type,
    )

    return [
        WhaleAlertResponse(
            transaction_hash=a.transaction_hash,
            chain=a.chain,
            from_address=a.from_address,
            to_address=a.to_address,
            amount_usd=a.amount_usd,
            token=a.token,
            timestamp=a.timestamp,
            alert_type=a.alert_type.value,
            description=a.description,
        )
        for a in alerts
    ]


@router.get("/summary", response_model=WhaleSummaryResponse)
async def whale_summary(
    request: Request,
):
    """
    Get aggregated whale activity summary for the last 24 hours.

    Includes total transactions, volume, exchange flows,
    stablecoin minting, and risk signal.
    """
    components = _get_components(request)
    summary = get_whale_summary(
        onchain_collector=components["onchain_collector"]
    )

    return WhaleSummaryResponse(
        total_whale_txns_24h=summary.get("total_whale_txns_24h", 0),
        total_volume_usd_24h=summary.get("total_volume_usd_24h", 0),
        net_exchange_flow=summary.get("net_exchange_flow", 0),
        largest_txns=[
            WhaleAlertResponse(**t) for t in summary.get("largest_txns", [])
        ],
        stablecoin_minting=summary.get("stablecoin_minting", {}),
        risk_signal=summary.get("risk_signal", "neutral"),
        exchange_flow_breakdown=summary.get(
            "exchange_flow_breakdown", {}
        ),
    )


@router.get("/exchange-flows", response_model=ExchangeFlowResponse)
async def whale_exchange_flows(
    request: Request,
    chain: Optional[str] = Query(
        None, description="Filter by chain (e.g., ethereum, bitcoin)"
    ),
    days: int = Query(7, description="Lookback period in days"),
):
    """
    Get exchange flow data for whale transactions.

    Shows inflow/outflow volumes and net flow direction
    to assess market pressure.
    """
    components = _get_components(request)
    flows = get_exchange_flows(
        onchain_collector=components["onchain_collector"],
        chain=chain,
        days=days,
    )

    return ExchangeFlowResponse(
        chain=flows.get("chain", "all"),
        period_days=flows.get("period_days", 7),
        inflow_volume_usd=flows.get("inflow_volume_usd", 0),
        outflow_volume_usd=flows.get("outflow_volume_usd", 0),
        net_flow_usd=flows.get("net_flow_usd", 0),
        inflow_count=flows.get("inflow_count", 0),
        outflow_count=flows.get("outflow_count", 0),
        risk_signal=flows.get("risk_signal", "neutral"),
    )


@router.get("/stablecoin-ratio")
async def whale_stablecoin_ratio(
    request: Request,
):
    """
    Get the current stablecoin ratio.

    A high ratio indicates potential buying power in the market.
    """
    components = _get_components(request)
    ratio = get_stablecoin_ratio(
        onchain_collector=components["onchain_collector"]
    )

    return {"stablecoin_ratio": ratio}


@router.get("/status", response_model=WhaleStatusResponse)
async def whale_status(
    request: Request,
):
    """Get the status of the whale tracking system."""
    components = _get_components(request)
    status = get_whale_status(
        onchain_collector=components["onchain_collector"]
    )

    return WhaleStatusResponse(
        total_alerts=status.get("total_alerts", 0),
        min_whale_amount=status.get("min_whale_amount", 1000000),
        has_collector=status.get("has_collector", False),
    )
