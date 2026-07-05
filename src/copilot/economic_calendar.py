"""
Economic Calendar
=================
Economic event tracking and risk assessment system. Monitors
key economic events (CPI, FOMC, NFP, GDP, etc.) and computes
event risk scores for the trading portfolio.

Provides pre-event positioning recommendations and
post-event impact analysis.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class EventImportance(Enum):
    """Importance level of an economic event."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class EventCategory(Enum):
    """Category of economic event."""

    CENTRAL_BANK = "central_bank"  # FOMC, ECB, BOJ decisions
    INFLATION = "inflation"  # CPI, PPI, PCE
    EMPLOYMENT = "employment"  # NFP, unemployment, jobless claims
    GDP = "gdp"  # GDP releases
    TRADE = "trade"  # Trade balance, tariffs
    CONSUMER = "consumer"  # Consumer confidence, retail sales
    HOUSING = "housing"  # Housing starts, building permits
    ENERGY = "energy"  # OPEC meetings, inventory reports
    GEOPOLITICAL = "geopolitical"  # Elections, policy changes


@dataclass
class EconomicEvent:
    """A scheduled economic event."""

    title: str
    category: EventCategory
    importance: EventImportance
    event_time: datetime
    country: str = "US"
    previous_value: Optional[float] = None
    expected_value: Optional[float] = None
    actual_value: Optional[float] = None
    impact_score: Optional[float] = None  # -10 to +10
    description: str = ""
    symbols_affected: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "category": self.category.value,
            "importance": self.importance.value,
            "event_time": self.event_time.isoformat(),
            "country": self.country,
            "previous_value": self.previous_value,
            "expected_value": self.expected_value,
            "actual_value": self.actual_value,
            "impact_score": self.impact_score,
            "description": self.description,
            "symbols_affected": self.symbols_affected,
        }


@dataclass
class EventRiskAssessment:
    """Risk assessment for an upcoming economic event."""

    event: EconomicEvent
    risk_level: str  # low, moderate, high, extreme
    portfolio_exposure_at_risk: float  # USD amount at risk
    recommended_action: str
    confidence: float  # 0 to 1
    reasoning: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event": self.event.to_dict(),
            "risk_level": self.risk_level,
            "portfolio_exposure_at_risk": self.portfolio_exposure_at_risk,
            "recommended_action": self.recommended_action,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
        }


# Pre-defined economic events calendar
DEFAULT_EVENTS: List[Dict[str, Any]] = [
    {
        "title": "FOMC Interest Rate Decision",
        "category": EventCategory.CENTRAL_BANK,
        "importance": EventImportance.CRITICAL,
        "country": "US",
        "description": "Federal Reserve interest rate decision with "
        "major impact on all markets",
        "symbols_affected": ["BTC", "ETH", "SPX", "DXY"],
    },
    {
        "title": "Consumer Price Index (CPI)",
        "category": EventCategory.INFLATION,
        "importance": EventImportance.HIGH,
        "country": "US",
        "description": "Monthly inflation data - key indicator for "
        "Fed policy expectations",
        "symbols_affected": ["BTC", "ETH", "DXY"],
    },
    {
        "title": "Non-Farm Payrolls (NFP)",
        "category": EventCategory.EMPLOYMENT,
        "importance": EventImportance.HIGH,
        "country": "US",
        "description": "Monthly employment report - major market mover",
        "symbols_affected": ["BTC", "ETH", "DXY"],
    },
    {
        "title": "GDP Growth Rate",
        "category": EventCategory.GDP,
        "importance": EventImportance.HIGH,
        "country": "US",
        "description": "Quarterly GDP growth - broad economic health indicator",
        "symbols_affected": ["BTC", "ETH", "SPX"],
    },
    {
        "title": "Producer Price Index (PPI)",
        "category": EventCategory.INFLATION,
        "importance": EventImportance.MEDIUM,
        "country": "US",
        "description": "Wholesale inflation - leading indicator for CPI",
        "symbols_affected": ["BTC", "ETH"],
    },
    {
        "title": "Initial Jobless Claims",
        "category": EventCategory.EMPLOYMENT,
        "importance": EventImportance.MEDIUM,
        "country": "US",
        "description": "Weekly unemployment claims - labor market health",
        "symbols_affected": ["BTC", "ETH"],
    },
    {
        "title": "Retail Sales",
        "category": EventCategory.CONSUMER,
        "importance": EventImportance.MEDIUM,
        "country": "US",
        "description": "Monthly consumer spending - consumption indicator",
        "symbols_affected": ["BTC", "ETH"],
    },
    {
        "title": "Consumer Confidence Index",
        "category": EventCategory.CONSUMER,
        "importance": EventImportance.MEDIUM,
        "country": "US",
        "description": "Consumer sentiment - forward-looking spending indicator",
        "symbols_affected": ["BTC", "ETH"],
    },
    {
        "title": "Fed Chair Speech",
        "category": EventCategory.CENTRAL_BANK,
        "importance": EventImportance.HIGH,
        "country": "US",
        "description": "Fed Chair public remarks - policy signal",
        "symbols_affected": ["BTC", "ETH", "DXY"],
    },
    {
        "title": "ECB Interest Rate Decision",
        "category": EventCategory.CENTRAL_BANK,
        "importance": EventImportance.HIGH,
        "country": "EU",
        "description": "European Central Bank rate decision",
        "symbols_affected": ["BTC", "ETH", "EUR"],
    },
    {
        "title": "BOJ Interest Rate Decision",
        "category": EventCategory.CENTRAL_BANK,
        "importance": EventImportance.HIGH,
        "country": "JP",
        "description": "Bank of Japan rate decision - affects carry trades",
        "symbols_affected": ["BTC", "ETH", "JPY"],
    },
    {
        "title": "US Treasury Refunding Announcement",
        "category": EventCategory.CENTRAL_BANK,
        "importance": EventImportance.HIGH,
        "country": "US",
        "description": "Treasury bond issuance plans - affects yields and DXY",
        "symbols_affected": ["BTC", "ETH", "DXY"],
    },
    {
        "title": "OPEC Meeting",
        "category": EventCategory.ENERGY,
        "importance": EventImportance.HIGH,
        "country": "Global",
        "description": "OPEC production decision - affects energy prices and inflation",
        "symbols_affected": ["BTC", "ETH"],
    },
    {
        "title": "US Presidential Election",
        "category": EventCategory.GEOPOLITICAL,
        "importance": EventImportance.CRITICAL,
        "country": "US",
        "description": "Major geopolitical event with broad market implications",
        "symbols_affected": ["BTC", "ETH", "SPX", "DXY"],
    },
]


class EconomicCalendar:
    """
    Economic event tracking and risk assessment system.

    Maintains a calendar of scheduled economic events, tracks
    actual vs expected values, and provides pre-event risk
    assessments for portfolio positioning.
    """

    def __init__(self):
        self._events: List[EconomicEvent] = []
        self._initialize_defaults()
        logger.info("EconomicCalendar initialized with %d events", len(self._events))

    def _initialize_defaults(self):
        """Initialize default economic events."""
        for event_data in DEFAULT_EVENTS:
            # Schedule events at reasonable future dates
            # In production, these would come from a data feed
            event = EconomicEvent(
                title=event_data["title"],
                category=event_data["category"],
                importance=event_data["importance"],
                event_time=datetime.utcnow() + timedelta(days=7),
                country=event_data["country"],
                description=event_data["description"],
                symbols_affected=event_data["symbols_affected"],
            )
            self._events.append(event)

    def add_event(self, event: EconomicEvent) -> None:
        """Add a custom economic event."""
        self._events.append(event)

    def get_upcoming_events(
        self,
        days: int = 7,
        min_importance: str = "low",
        category: Optional[EventCategory] = None,
    ) -> List[EconomicEvent]:
        """
        Get upcoming economic events.

        Args:
            days: Lookahead period in days
            min_importance: Minimum importance level
            category: Optional category filter

        Returns:
            List of upcoming EconomicEvent objects
        """
        now = datetime.utcnow()
        cutoff = now + timedelta(days=days)

        importance_levels = {
            "low": 0,
            "medium": 1,
            "high": 2,
            "critical": 3,
        }
        min_level = importance_levels.get(min_importance, 0)

        filtered = []
        for event in self._events:
            if event.event_time < now or event.event_time > cutoff:
                continue
            if importance_levels.get(event.importance.value, 0) < min_level:
                continue
            if category and event.category != category:
                continue
            filtered.append(event)

        # Sort by event time ascending
        filtered.sort(key=lambda e: e.event_time)
        return filtered

    def get_events_by_date(
        self,
        date: datetime,
    ) -> List[EconomicEvent]:
        """Get all events on a specific date."""
        return [
            e
            for e in self._events
            if e.event_time.date() == date.date()
        ]

    def get_past_events(
        self,
        days: int = 7,
        category: Optional[EventCategory] = None,
    ) -> List[EconomicEvent]:
        """Get past events with actual values."""
        now = datetime.utcnow()
        cutoff = now - timedelta(days=days)

        filtered = []
        for event in self._events:
            if event.event_time < cutoff or event.event_time > now:
                continue
            if category and event.category != category:
                continue
            filtered.append(event)

        filtered.sort(key=lambda e: e.event_time, reverse=True)
        return filtered

    def record_event_result(
        self,
        event_title: str,
        actual_value: float,
        impact_score: float,
    ) -> Optional[EconomicEvent]:
        """
        Record the actual result of an economic event.

        Args:
            event_title: Title of the event
            actual_value: Actual released value
            impact_score: Market impact score (-10 to +10)

        Returns:
            Updated EconomicEvent or None if not found
        """
        for event in self._events:
            if event.title == event_title and event.actual_value is None:
                event.actual_value = actual_value
                event.impact_score = impact_score
                logger.info(
                    f"Event result recorded: {event_title} = {actual_value}"
                )
                return event
        return None

    def assess_event_risk(
        self,
        event: EconomicEvent,
        portfolio_value: float = 0.0,
        positions: Optional[List[Dict[str, Any]]] = None,
    ) -> EventRiskAssessment:
        """
        Assess risk for an upcoming economic event.

        Args:
            event: The economic event to assess
            portfolio_value: Current portfolio value
            positions: Current positions for exposure calculation

        Returns:
            EventRiskAssessment with risk level and recommendations
        """
        positions = positions or []

        # Base risk level from event importance
        risk_map = {
            EventImportance.LOW: "low",
            EventImportance.MEDIUM: "moderate",
            EventImportance.HIGH: "high",
            EventImportance.CRITICAL: "extreme",
        }
        risk_level = risk_map.get(event.importance, "moderate")

        # Calculate portfolio exposure at risk
        exposure_at_risk = 0.0
        for pos in positions:
            symbol = pos.get("symbol", "")
            if symbol in event.symbols_affected:
                exposure_at_risk += abs(pos.get("market_value", 0))

        # If no specific positions, estimate based on portfolio value
        if exposure_at_risk == 0 and portfolio_value > 0:
            # Assume 20% of portfolio is exposed to major events
            exposure_at_risk = portfolio_value * 0.20

        # Generate recommendation
        recommended_action = self._get_recommendation(
            risk_level, exposure_at_risk, portfolio_value
        )

        # Confidence based on event proximity
        hours_until = (
            event.event_time - datetime.utcnow()
        ).total_seconds() / 3600
        if hours_until < 24:
            confidence = 0.9
        elif hours_until < 72:
            confidence = 0.7
        elif hours_until < 168:
            confidence = 0.5
        else:
            confidence = 0.3

        # Build reasoning
        reasoning = self._build_risk_reasoning(
            event, risk_level, exposure_at_risk, hours_until
        )

        return EventRiskAssessment(
            event=event,
            risk_level=risk_level,
            portfolio_exposure_at_risk=round(exposure_at_risk, 2),
            recommended_action=recommended_action,
            confidence=confidence,
            reasoning=reasoning,
        )

    def _get_recommendation(
        self,
        risk_level: str,
        exposure_at_risk: float,
        portfolio_value: float,
    ) -> str:
        """Generate positioning recommendation based on risk."""
        exposure_pct = (
            exposure_at_risk / max(portfolio_value, 1) * 100
            if portfolio_value > 0
            else 0
        )

        if risk_level == "extreme":
            if exposure_pct > 30:
                return (
                    "CRITICAL: Reduce exposure to affected assets by 50%+ "
                    "before event. Consider hedging with options."
                )
            return (
                "HIGH ALERT: Monitor closely. Consider reducing "
                "position sizes by 25-50%."
            )
        elif risk_level == "high":
            if exposure_pct > 40:
                return (
                    "Reduce position sizes in affected assets by 25% "
                    "before event. Set wide stops."
                )
            return (
                "Monitor event closely. Maintain current positions "
                "but set appropriate stop-losses."
            )
        elif risk_level == "moderate":
            return (
                "No action needed. Monitor event for potential "
                "volatility opportunities."
            )
        else:
            return "No action needed. Low impact expected."

    def _build_risk_reasoning(
        self,
        event: EconomicEvent,
        risk_level: str,
        exposure_at_risk: float,
        hours_until: float,
    ) -> str:
        """Build human-readable reasoning for risk assessment."""
        parts = []

        parts.append(
            f"{event.title} ({event.importance.value} importance) "
            f"in {hours_until:.0f} hours"
        )

        if event.expected_value is not None and event.previous_value is not None:
            delta = event.expected_value - event.previous_value
            direction = "above" if delta > 0 else "below"
            parts.append(
                f"Market expects {event.expected_value} "
                f"({direction} previous {event.previous_value})"
            )

        if exposure_at_risk > 0:
            parts.append(
                f"${exposure_at_risk:,.0f} portfolio exposure at risk"
            )

        parts.append(f"Risk level: {risk_level.upper()}")

        return ". ".join(parts)

    def get_event_dashboard(
        self,
        days: int = 14,
        portfolio_value: float = 0.0,
        positions: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Get a complete event risk dashboard.

        Args:
            days: Lookahead period
            portfolio_value: Current portfolio value
            positions: Current positions

        Returns:
            Dict with upcoming events, risk assessments, and summary
        """
        positions = positions or []
        upcoming = self.get_upcoming_events(days=days)

        assessments = []
        for event in upcoming:
            assessment = self.assess_event_risk(
                event=event,
                portfolio_value=portfolio_value,
                positions=positions,
            )
            assessments.append(assessment)

        # Summary stats
        critical_count = sum(
            1 for a in assessments if a.risk_level == "extreme"
        )
        high_count = sum(1 for a in assessments if a.risk_level == "high")
        moderate_count = sum(
            1 for a in assessments if a.risk_level == "moderate"
        )

        total_exposure_at_risk = sum(
            a.portfolio_exposure_at_risk for a in assessments
        )

        return {
            "total_upcoming_events": len(upcoming),
            "critical_events": critical_count,
            "high_risk_events": high_count,
            "moderate_risk_events": moderate_count,
            "total_exposure_at_risk": round(total_exposure_at_risk, 2),
            "assessments": [a.to_dict() for a in assessments],
        }

    def get_status(self) -> Dict[str, Any]:
        """Get calendar status."""
        now = datetime.utcnow()
        upcoming = [e for e in self._events if e.event_time > now]
        past = [e for e in self._events if e.event_time <= now]
        return {
            "total_events": len(self._events),
            "upcoming_events": len(upcoming),
            "past_events": len(past),
            "next_event": (
                min(upcoming, key=lambda e: e.event_time).title
                if upcoming
                else None
            ),
        }

    def reset(self) -> None:
        """Reset all events."""
        self._events.clear()
        self._initialize_defaults()
