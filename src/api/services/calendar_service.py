"""
Economic Calendar Service
=========================
Business logic layer connecting the economic calendar to the API.
"""

import logging
from typing import Any, Dict, List, Optional

from copilot.economic_calendar import (
    EconomicCalendar,
    EventCategory,
)

logger = logging.getLogger(__name__)

# Singleton instance
_calendar: Optional[EconomicCalendar] = None


def get_calendar() -> EconomicCalendar:
    """Get or create the economic calendar singleton."""
    global _calendar
    if _calendar is None:
        _calendar = EconomicCalendar()
    return _calendar


def get_upcoming_events(
    days: int = 7,
    min_importance: str = "low",
    category: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Get upcoming economic events.

    Args:
        days: Lookahead period in days
        min_importance: Minimum importance level
        category: Optional category filter

    Returns:
        List of event dicts
    """
    calendar = get_calendar()

    cat_enum = None
    if category:
        try:
            cat_enum = EventCategory(category)
        except ValueError:
            pass

    events = calendar.get_upcoming_events(
        days=days,
        min_importance=min_importance,
        category=cat_enum,
    )
    return [e.to_dict() for e in events]


def get_event_dashboard(
    days: int = 14,
    portfolio_value: float = 0.0,
    positions: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Get complete event risk dashboard.

    Args:
        days: Lookahead period
        portfolio_value: Current portfolio value
        positions: Current positions

    Returns:
        Dashboard dict with assessments
    """
    calendar = get_calendar()
    return calendar.get_event_dashboard(
        days=days,
        portfolio_value=portfolio_value,
        positions=positions or [],
    )


def get_calendar_status() -> Dict[str, Any]:
    """Get the status of the economic calendar."""
    calendar = get_calendar()
    return calendar.get_status()
