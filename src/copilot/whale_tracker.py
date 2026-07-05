"""
Whale Tracker
=============
Whale transaction analysis and alerting system. Leverages the existing
OnChainMetricsCollector to provide aggregated whale tracking, exchange
flow analysis, and actionable alerts.

Key Concepts:
- WhaleAlert: A detected large transaction
- WhaleSummary: Aggregated whale activity overview
- WhaleTracker: Orchestrates whale monitoring and alerting
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional

from alternative_data.onchain_metrics import (
    ChainType,
    OnChainMetricsCollector,
    WhaleTransaction,
)

logger = logging.getLogger(__name__)


class AlertType(Enum):
    """Types of whale alerts."""

    EXCHANGE_INFLOW = "exchange_inflow"
    EXCHANGE_OUTFLOW = "exchange_outflow"
    WHALE_MOVE = "whale_move"
    STABLECOIN_MINT = "stablecoin_mint"
    WHALE_ACCUMULATION = "whale_accumulation"
    WHALE_DISTRIBUTION = "whale_distribution"


@dataclass
class WhaleAlert:
    """A detected whale transaction alert."""

    transaction_hash: str
    chain: str
    from_address: str
    to_address: str
    amount_usd: float
    token: str
    timestamp: datetime
    alert_type: AlertType
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "transaction_hash": self.transaction_hash,
            "chain": self.chain,
            "from_address": self.from_address,
            "to_address": self.to_address,
            "amount_usd": self.amount_usd,
            "token": self.token,
            "timestamp": self.timestamp.isoformat(),
            "alert_type": self.alert_type.value,
            "description": self.description,
        }


@dataclass
class WhaleSummary:
    """Aggregated whale activity summary."""

    total_whale_txns_24h: int
    total_volume_usd_24h: float
    net_exchange_flow: float  # positive = inflow to exchanges (bearish)
    largest_txns: List[WhaleAlert]
    stablecoin_minting: Dict[str, float]
    risk_signal: str  # bullish, neutral, bearish
    exchange_flow_breakdown: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_whale_txns_24h": self.total_whale_txns_24h,
            "total_volume_usd_24h": self.total_volume_usd_24h,
            "net_exchange_flow": self.net_exchange_flow,
            "largest_txns": [t.to_dict() for t in self.largest_txns[:5]],
            "stablecoin_minting": self.stablecoin_minting,
            "risk_signal": self.risk_signal,
            "exchange_flow_breakdown": self.exchange_flow_breakdown,
        }


# Thresholds for whale detection
WHALE_THRESHOLD_USD = 1_000_000  # $1M minimum for whale alert
EXCHANGE_INFLOW_THRESHOLD = 10_000_000  # $10M inflow triggers bearish signal
EXCHANGE_OUTFLOW_THRESHOLD = 10_000_000  # $10M outflow triggers bullish signal


class WhaleTracker:
    """
    Tracks and analyzes whale transactions across multiple chains.

    Leverages the existing OnChainMetricsCollector for raw data
    and adds aggregation, alerting, and signal generation.
    """

    def __init__(
        self,
        onchain_collector: Optional[OnChainMetricsCollector] = None,
        min_whale_amount: float = WHALE_THRESHOLD_USD,
    ):
        self._collector = onchain_collector or OnChainMetricsCollector()
        self._min_whale_amount = min_whale_amount
        self._alerts: List[WhaleAlert] = []
        self._max_alerts = 10000
        logger.info(
            "WhaleTracker initialized (min_whale_amount=$%.0f)",
            min_whale_amount,
        )

    def set_collector(self, collector: OnChainMetricsCollector) -> None:
        """Set or update the on-chain metrics collector."""
        self._collector = collector

    async def collect_alerts(self) -> List[WhaleAlert]:
        """
        Collect whale alerts from all configured chains.

        Returns:
            List of new WhaleAlert objects detected
        """
        new_alerts: List[WhaleAlert] = []

        for chain in ChainType:
            try:
                chain_alerts = await self._collect_alerts_for_chain(chain)
                new_alerts.extend(chain_alerts)
            except Exception as e:
                logger.error(
                    "Failed to collect whale alerts for %s: %s",
                    chain.value,
                    e,
                )

        self._alerts.extend(new_alerts)
        self._trim_alerts()

        return new_alerts

    async def _collect_alerts_for_chain(
        self, chain: ChainType
    ) -> List[WhaleAlert]:
        """Collect whale alerts for a specific chain."""
        alerts: List[WhaleAlert] = []

        # Detect whale transactions
        transactions = await self._collector._detect_whale_transactions(
            chain, min_amount_usd=self._min_whale_amount
        )

        for tx in transactions:
            # Determine alert type
            alert_type = self._classify_transaction(tx)

            description = self._build_alert_description(tx, alert_type)

            alert = WhaleAlert(
                transaction_hash=tx.transaction_hash,
                chain=chain.value,
                from_address=tx.from_address,
                to_address=tx.to_address,
                amount_usd=tx.amount_usd,
                token=tx.token or "Unknown",
                timestamp=tx.timestamp,
                alert_type=alert_type,
                description=description,
            )
            alerts.append(alert)

        return alerts

    def _classify_transaction(
        self, tx: WhaleTransaction
    ) -> AlertType:
        """Classify a whale transaction by its type."""
        to_lower = tx.to_address.lower() if tx.to_address else ""
        from_lower = tx.from_address.lower() if tx.from_address else ""

        # Known exchange addresses (simplified)
        exchange_addresses = {
            "binance", "coinbase", "kraken", "bitfinex", "huobi",
            "okx", "bybit", "gate", "kucoin",
        }

        is_to_exchange = any(
            addr in to_lower for addr in exchange_addresses
        )
        is_from_exchange = any(
            addr in from_lower for addr in exchange_addresses
        )

        if is_to_exchange:
            return AlertType.EXCHANGE_INFLOW
        elif is_from_exchange:
            return AlertType.EXCHANGE_OUTFLOW
        else:
            return AlertType.WHALE_MOVE

    def _build_alert_description(
        self, tx: WhaleTransaction, alert_type: AlertType
    ) -> str:
        """Build a human-readable description for a whale alert."""
        amount_m = tx.amount_usd / 1_000_000

        descriptions = {
            AlertType.EXCHANGE_INFLOW: (
                f"${amount_m:.1f}M {tx.token or 'tokens'} moved to exchange "
                f"— potential selling pressure"
            ),
            AlertType.EXCHANGE_OUTFLOW: (
                f"${amount_m:.1f}M {tx.token or 'tokens'} withdrawn from "
                f"exchange — potential accumulation"
            ),
            AlertType.WHALE_MOVE: (
                f"${amount_m:.1f}M {tx.token or 'tokens'} moved between "
                f"whale wallets"
            ),
            AlertType.STABLECOIN_MINT: (
                f"${amount_m:.1f}M stablecoins minted — potential buying power"
            ),
            AlertType.WHALE_ACCUMULATION: (
                f"Whale accumulating {tx.token or 'tokens'} — "
                f"${amount_m:.1f}M total"
            ),
            AlertType.WHALE_DISTRIBUTION: (
                f"Whale distributing {tx.token or 'tokens'} — "
                f"${amount_m:.1f}M total"
            ),
        }

        return descriptions.get(
            alert_type,
            f"Whale transaction: ${amount_m:.1f}M {tx.token or 'tokens'}",
        )

    def get_summary(self) -> WhaleSummary:
        """Get aggregated whale activity summary."""
        # Filter alerts from last 24 hours
        cutoff = datetime.utcnow() - timedelta(hours=24)
        recent = [a for a in self._alerts if a.timestamp >= cutoff]

        # Compute metrics
        total_txns = len(recent)
        total_volume = sum(a.amount_usd for a in recent)

        # Exchange flow analysis
        inflows = [
            a
            for a in recent
            if a.alert_type == AlertType.EXCHANGE_INFLOW
        ]
        outflows = [
            a
            for a in recent
            if a.alert_type == AlertType.EXCHANGE_OUTFLOW
        ]

        inflow_volume = sum(a.amount_usd for a in inflows)
        outflow_volume = sum(a.amount_usd for a in outflows)
        net_flow = inflow_volume - outflow_volume

        # Exchange flow breakdown
        flow_breakdown: Dict[str, float] = {}
        for alert in recent:
            if alert.alert_type in (
                AlertType.EXCHANGE_INFLOW,
                AlertType.EXCHANGE_OUTFLOW,
            ):
                key = f"{alert.chain}_{alert.alert_type.value}"
                flow_breakdown[key] = (
                    flow_breakdown.get(key, 0) + alert.amount_usd
                )

        # Stablecoin minting
        stablecoin_minting: Dict[str, float] = {}
        for alert in recent:
            if alert.alert_type == AlertType.STABLECOIN_MINT:
                token = alert.token
                stablecoin_minting[token] = (
                    stablecoin_minting.get(token, 0) + alert.amount_usd
                )

        # Risk signal
        risk_signal = self._compute_risk_signal(
            net_flow, inflow_volume, outflow_volume
        )

        # Largest transactions
        largest = sorted(recent, key=lambda a: a.amount_usd, reverse=True)

        return WhaleSummary(
            total_whale_txns_24h=total_txns,
            total_volume_usd_24h=total_volume,
            net_exchange_flow=net_flow,
            largest_txns=largest[:10],
            stablecoin_minting=stablecoin_minting,
            risk_signal=risk_signal,
            exchange_flow_breakdown=flow_breakdown,
        )

    def _compute_risk_signal(
        self,
        net_flow: float,
        inflow_volume: float,
        outflow_volume: float,
    ) -> str:
        """Compute risk signal based on exchange flows."""
        if net_flow > EXCHANGE_INFLOW_THRESHOLD:
            return "bearish"
        elif net_flow < -EXCHANGE_OUTFLOW_THRESHOLD:
            return "bullish"
        elif net_flow > 0:
            return "slightly_bearish"
        elif net_flow < 0:
            return "slightly_bullish"
        return "neutral"

    def get_exchange_flows(
        self,
        chain: Optional[str] = None,
        days: int = 7,
    ) -> Dict[str, Any]:
        """
        Get exchange flow data for analysis.

        Args:
            chain: Optional chain filter
            days: Lookback period in days

        Returns:
            Dict with inflow/outflow volumes and net flow
        """
        cutoff = datetime.utcnow() - timedelta(days=days)
        relevant = [
            a
            for a in self._alerts
            if a.timestamp >= cutoff
            and a.alert_type
            in (AlertType.EXCHANGE_INFLOW, AlertType.EXCHANGE_OUTFLOW)
        ]

        if chain:
            relevant = [a for a in relevant if a.chain == chain]

        inflows = [
            a for a in relevant if a.alert_type == AlertType.EXCHANGE_INFLOW
        ]
        outflows = [
            a
            for a in relevant
            if a.alert_type == AlertType.EXCHANGE_OUTFLOW
        ]

        inflow_volume = sum(a.amount_usd for a in inflows)
        outflow_volume = sum(a.amount_usd for a in outflows)

        return {
            "chain": chain or "all",
            "period_days": days,
            "inflow_volume_usd": inflow_volume,
            "outflow_volume_usd": outflow_volume,
            "net_flow_usd": inflow_volume - outflow_volume,
            "inflow_count": len(inflows),
            "outflow_count": len(outflows),
            "risk_signal": self._compute_risk_signal(
                inflow_volume - outflow_volume,
                inflow_volume,
                outflow_volume,
            ),
        }

    def get_stablecoin_ratio(self) -> Optional[float]:
        """
        Get the stablecoin ratio from the on-chain collector.

        Returns:
            Ratio of stablecoin market cap to total market cap, or None
        """
        return self._collector.get_stablecoin_ratio()

    def get_alerts(
        self,
        limit: int = 20,
        min_amount: Optional[float] = None,
        alert_type: Optional[str] = None,
    ) -> List[WhaleAlert]:
        """
        Get whale alerts with optional filtering.

        Args:
            limit: Maximum number of alerts to return
            min_amount: Minimum transaction amount in USD
            alert_type: Filter by alert type

        Returns:
            Filtered list of WhaleAlert objects
        """
        filtered = list(self._alerts)

        if min_amount is not None:
            filtered = [
                a for a in filtered if a.amount_usd >= min_amount
            ]

        if alert_type is not None:
            filtered = [
                a
                for a in filtered
                if a.alert_type.value == alert_type
            ]

        # Sort by timestamp descending (most recent first)
        filtered.sort(key=lambda a: a.timestamp, reverse=True)

        return filtered[:limit]

    def get_status(self) -> Dict[str, Any]:
        """Get tracker status."""
        return {
            "total_alerts": len(self._alerts),
            "min_whale_amount": self._min_whale_amount,
            "has_collector": self._collector is not None,
        }

    def reset(self) -> None:
        """Reset all stored alerts."""
        self._alerts.clear()

    def _trim_alerts(self) -> None:
        """Trim alert storage to max_alerts."""
        while len(self._alerts) > self._max_alerts:
            self._alerts.pop(0)
