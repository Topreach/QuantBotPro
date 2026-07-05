"""
Trade Journal Service
=====================
Business logic layer connecting the trade journal to the API.
"""

import logging
from typing import Any, Dict, List, Optional

from copilot.trade_journal import TradeJournal, TradeEntry

logger = logging.getLogger(__name__)

# Singleton instance
_journal: Optional[TradeJournal] = None


def get_journal() -> TradeJournal:
    """Get or create the trade journal singleton."""
    global _journal
    if _journal is None:
        _journal = TradeJournal()
    return _journal


def record_entry(
    symbol: str,
    side: str,
    price: float,
    quantity: float,
    reason: str = "",
    strategy: str = "",
    regime: str = "",
    tags: Optional[List[str]] = None,
) -> TradeEntry:
    """
    Record a trade entry in the journal.

    Args:
        symbol: Trading symbol
        side: long or short
        price: Entry price
        quantity: Position quantity
        reason: Reason for entering
        strategy: Strategy name
        regime: Market regime at entry
        tags: Optional tags

    Returns:
        The created TradeEntry
    """
    journal = get_journal()
    return journal.record_entry(
        symbol=symbol,
        side=side,
        price=price,
        quantity=quantity,
        reason=reason,
        strategy=strategy,
        regime=regime,
        tags=tags,
    )


def record_exit(
    symbol: str,
    price: float,
    reason: str = "",
) -> Optional[TradeEntry]:
    """
    Record a trade exit.

    Args:
        symbol: Trading symbol
        price: Exit price
        reason: Reason for exiting

    Returns:
        Updated TradeEntry or None if no open trade found
    """
    journal = get_journal()
    return journal.record_exit(
        symbol=symbol,
        price=price,
        reason=reason,
    )


def get_open_trades() -> List[Dict[str, Any]]:
    """Get all currently open trades."""
    journal = get_journal()
    return [t.to_dict() for t in journal.get_open_trades()]


def get_closed_trades(
    symbol: Optional[str] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """Get closed trades, optionally filtered by symbol."""
    journal = get_journal()
    return [
        t.to_dict() for t in journal.get_closed_trades(
            symbol=symbol, limit=limit
        )
    ]


def get_journal_summary() -> Dict[str, Any]:
    """Get summary statistics from the trade journal."""
    journal = get_journal()
    return journal.get_summary().to_dict()


def get_journal_status() -> Dict[str, Any]:
    """Get the status of the trade journal."""
    journal = get_journal()
    return journal.get_status()
