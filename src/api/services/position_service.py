"""
Position Service
================
Wraps PositionManager for API consumption.
"""

import logging
from typing import Any, Dict, List, Optional

from api.models.positions import (
    ClosedPositionsResponse,
    OpenPositionsResponse,
    PositionItem,
    PositionSummaryResponse,
)
from api.middleware import NotFoundException

logger = logging.getLogger(__name__)


def _position_to_item(pos: Any) -> PositionItem:
    """Convert a Position object to a PositionItem model."""
    # Try to extract leverage from position object
    leverage = getattr(pos, 'leverage', None)
    if leverage is None and hasattr(pos, 'quantity') and hasattr(pos, 'entry_price'):
        # Estimate leverage from notional exposure vs capital if available
        try:
            pos_mgr = getattr(pos, '_position_manager', None)
            if pos_mgr is not None and hasattr(pos_mgr, 'get_total_exposure'):
                total_exposure = pos_mgr.get_total_exposure()
                if total_exposure and total_exposure > 0:
                    # Rough estimate: position notional / total exposure
                    notional = abs(pos.quantity * pos.entry_price)
                    leverage = round(notional / total_exposure, 1)
        except Exception:
            pass

    return PositionItem(
        strategy=pos.strategy,
        symbol=pos.symbol,
        direction=pos.direction,
        quantity=pos.quantity,
        entry_price=pos.entry_price,
        entry_time=pos.entry_time,
        current_price=pos.current_price,
        unrealized_pnl=pos.unrealized_pnl,
        realized_pnl=pos.realized_pnl,
        total_pnl=pos.total_pnl,
        return_pct=pos.return_pct,
        holding_time_hours=pos.holding_time_hours,
        fees_paid=pos.fees_paid,
        status=pos.status,
        exit_price=pos.exit_price,
        exit_time=pos.exit_time,
        leverage=leverage,
    )


def get_open_positions(position_manager: Any) -> OpenPositionsResponse:
    """
    Get all open positions.

    Args:
        position_manager: PositionManager instance

    Returns:
        OpenPositionsResponse model
    """
    positions = position_manager.get_open_positions()
    items = [_position_to_item(p) for p in positions]

    return OpenPositionsResponse(
        positions=items,
        total_count=len(items),
        total_unrealized_pnl=position_manager.get_total_unrealized_pnl(),
        total_exposure=position_manager.get_total_exposure(),
    )


def get_closed_positions(
    position_manager: Any,
    limit: int = 100,
) -> ClosedPositionsResponse:
    """
    Get recently closed positions.

    Args:
        position_manager: PositionManager instance
        limit: Maximum number of positions to return

    Returns:
        ClosedPositionsResponse model
    """
    positions = position_manager.get_closed_positions(limit=limit)
    items = [_position_to_item(p) for p in positions]

    return ClosedPositionsResponse(
        positions=items,
        total_count=len(items),
        total_realized_pnl=position_manager.get_total_realized_pnl(),
    )


def get_position_by_strategy(
    position_manager: Any,
    strategy: str,
) -> PositionItem:
    """
    Get position for a specific strategy.

    Args:
        position_manager: PositionManager instance
        strategy: Strategy name

    Returns:
        PositionItem model

    Raises:
        NotFoundException: If no position found for the strategy
    """
    pos = position_manager.get_position(strategy)
    if pos is None:
        raise NotFoundException(f"No position found for strategy: {strategy}")
    return _position_to_item(pos)


def get_position_stats(position_manager: Any) -> "PositionStatsResponse":
    """
    Get detailed position statistics.

    Args:
        position_manager: PositionManager instance

    Returns:
        PositionStatsResponse model
    """
    from api.models.positions import PositionStatsResponse
    summary = position_manager.get_position_summary()
    return PositionStatsResponse(
        total_trades=summary.get("n_closed", 0),
        win_rate=summary.get("win_rate", 0.0),
        avg_holding_hours=summary.get("avg_holding_hours", 0.0),
        avg_win=summary.get("avg_win", 0.0),
        avg_loss=summary.get("avg_loss", 0.0),
        profit_factor=summary.get("profit_factor", 0.0),
        max_drawdown=summary.get("max_drawdown", 0.0),
        largest_winner=summary.get("largest_winner", 0.0),
        largest_loser=summary.get("largest_loser", 0.0),
        total_pnl=summary.get("total_pnl", 0.0),
        total_realized_pnl=summary.get("total_realized_pnl", 0.0),
        total_unrealized_pnl=summary.get("total_unrealized_pnl", 0.0),
    )


def get_position_summary(position_manager: Any) -> PositionSummaryResponse:
    """
    Get position summary.

    Args:
        position_manager: PositionManager instance

    Returns:
        PositionSummaryResponse model
    """
    summary = position_manager.get_position_summary()

    open_items = [_position_to_item(p) for p in position_manager.get_open_positions()]
    closed_items = [
        _position_to_item(p)
        for p in position_manager.get_closed_positions(limit=5)
    ]

    return PositionSummaryResponse(
        n_open=summary.get("n_open", 0),
        n_closed=summary.get("n_closed", 0),
        total_exposure=summary.get("total_exposure", 0.0),
        total_unrealized_pnl=summary.get("total_unrealized_pnl", 0.0),
        total_realized_pnl=summary.get("total_realized_pnl", 0.0),
        total_pnl=summary.get("total_pnl", 0.0),
        win_rate=summary.get("win_rate", 0.0),
        avg_holding_hours=summary.get("avg_holding_hours", 0.0),
        avg_win=summary.get("avg_win", 0.0),
        avg_loss=summary.get("avg_loss", 0.0),
        profit_factor=summary.get("profit_factor", 0.0),
        max_drawdown=summary.get("max_drawdown", 0.0),
        largest_winner=summary.get("largest_winner", 0.0),
        largest_loser=summary.get("largest_loser", 0.0),
        open_positions=open_items,
        recent_closed=closed_items,
    )
