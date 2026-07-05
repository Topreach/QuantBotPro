"""
Portfolio Service
=================
Wraps the allocator and position manager for portfolio-level API responses.
"""

import logging
from typing import Any, Dict, List, Optional

from api.models.portfolio import (
    AllocationItem,
    AllocationResponse,
    PortfolioHistoryPoint,
    PortfolioHistoryResponse,
    PortfolioSummary,
)

logger = logging.getLogger(__name__)


def get_portfolio_summary(
    allocator: Any,
    position_manager: Any,
    initial_capital: float,
) -> PortfolioSummary:
    """
    Build a portfolio summary from engine components.

    Args:
        allocator: UncertaintyAwareAllocator instance
        position_manager: PositionManager instance
        initial_capital: Initial capital value

    Returns:
        PortfolioSummary model
    """
    total_realized = position_manager.get_total_realized_pnl()
    total_unrealized = position_manager.get_total_unrealized_pnl()
    total_pnl_val = total_realized + total_unrealized
    current_capital = initial_capital + total_pnl_val

    # Compute derived fields
    open_positions = position_manager.get_open_positions()
    closed_positions = position_manager.get_closed_positions()
    total_exposure = allocator.get_total_exposure()
    buying_power = max(0.0, current_capital - total_exposure)

    # Unique assets and strategies
    all_positions = open_positions + closed_positions
    unique_assets = set(p.symbol for p in all_positions if p.symbol)
    unique_strategies = set(p.strategy for p in all_positions if p.strategy)
    n_assets = len(unique_assets)
    n_strategies = len(unique_strategies)

    # Diversification score: based on how evenly capital is distributed
    # Higher is better. Use 1 - Herfindahl index normalized.
    if total_exposure > 0 and open_positions:
        weights = [abs(p.quantity) for p in open_positions]
        total_qty = sum(weights)
        if total_qty > 0:
            n = len(weights)
            if n <= 1:
                # Single position — no diversification benefit
                diversification_score = 0.0
            else:
                herfindahl = sum((w / total_qty) ** 2 for w in weights)
                diversification_score = max(0.0, min(1.0, 1.0 - (herfindahl - 1.0 / n) / (1.0 - 1.0 / n)))
        else:
            diversification_score = 0.5
    else:
        diversification_score = 0.5

    # Top asset concentration
    top_asset_concentration = 0.0
    if open_positions:
        position_values = {}
        for p in open_positions:
            position_values[p.symbol] = position_values.get(p.symbol, 0) + abs(p.quantity)
        if position_values and total_exposure > 0:
            top_asset_concentration = max(position_values.values()) / total_exposure

    # Rebalancing suggestions (simple heuristic)
    rebalancing_suggestions = []
    alloc_report = allocator.get_allocation_report()
    for name, pos in alloc_report.get("positions", {}).items():
        weight = pos.get("weight", 0)
        size_abs = pos.get("size_abs", 0)
        if weight > 0 and current_capital > 0:
            actual_pct = size_abs / current_capital
            target_pct = weight
            deviation = actual_pct - target_pct
            if deviation > 0.05:  # 5% over target
                rebalancing_suggestions.append({
                    "asset": pos.get("symbol", name),
                    "symbol": pos.get("symbol", ""),
                    "action": "sell",
                    "reason": f"Overweight by {deviation * 100:.1f}% vs target {target_pct * 100:.0f}%",
                    "description": f"Reduce {pos.get('symbol', name)} position",
                })
            elif deviation < -0.05:  # 5% under target
                rebalancing_suggestions.append({
                    "asset": pos.get("symbol", name),
                    "symbol": pos.get("symbol", ""),
                    "action": "buy",
                    "reason": f"Underweight by {abs(deviation) * 100:.1f}% vs target {target_pct * 100:.0f}%",
                    "description": f"Increase {pos.get('symbol', name)} position",
                })

    return PortfolioSummary(
        total_equity=current_capital,
        initial_capital=initial_capital,
        total_exposure=total_exposure,
        net_exposure=allocator.get_net_exposure(),
        exposure_ratio=allocator.get_exposure_ratio(),
        buying_power=buying_power,
        total_unrealized_pnl=total_unrealized,
        total_realized_pnl=total_realized,
        total_pnl=total_pnl_val,
        total_return_pct=(total_pnl_val / initial_capital * 100) if initial_capital > 0 else 0.0,
        day_change_pct=0.0,  # Would need daily snapshot tracking
        n_open_positions=len(open_positions),
        n_closed_positions=len(closed_positions),
        n_assets=n_assets,
        n_strategies=n_strategies,
        diversification_score=diversification_score,
        top_asset_concentration=top_asset_concentration,
        rebalancing_suggestions=rebalancing_suggestions,
    )


def get_portfolio_holdings(
    allocator: Any,
    position_manager: Any,
    initial_capital: float,
) -> list:
    """
    Build a list of portfolio holdings from current positions.

    Args:
        allocator: UncertaintyAwareAllocator instance
        position_manager: PositionManager instance
        initial_capital: Initial capital value

    Returns:
        List of holding dicts with asset, amount, value_usdt, portfolio_pct, pnl, pnl_pct
    """
    total_realized = position_manager.get_total_realized_pnl()
    total_unrealized = position_manager.get_total_unrealized_pnl()
    current_capital = initial_capital + total_realized + total_unrealized

    open_positions = position_manager.get_open_positions()
    holdings = []

    for pos in open_positions:
        value_usdt = abs(pos.quantity) * (pos.current_price or pos.entry_price or 0.0)
        pnl = pos.total_pnl
        entry_value = abs(pos.quantity) * pos.entry_price if pos.entry_price else abs(pos.quantity)
        pnl_pct = (pnl / entry_value * 100) if entry_value > 0 else 0.0
        portfolio_pct = (value_usdt / current_capital) if current_capital > 0 else 0.0

        holdings.append({
            "asset": pos.symbol,
            "symbol": pos.symbol,
            "amount": pos.quantity,
            "value_usdt": round(value_usdt, 2),
            "portfolio_pct": round(portfolio_pct, 4),
            "pnl": round(pnl, 2),
            "pnl_pct": round(pnl_pct, 2),
        })

    return holdings


def get_allocation_report(allocator: Any) -> AllocationResponse:
    """
    Get current allocation breakdown.

    Args:
        allocator: UncertaintyAwareAllocator instance

    Returns:
        AllocationResponse model
    """
    report = allocator.get_allocation_report()

    allocations = {}
    for name, pos in report.get("positions", {}).items():
        allocations[name] = AllocationItem(
            strategy=pos.get("strategy", name),
            symbol=pos.get("symbol", ""),
            direction=pos.get("direction", 0),
            size_usdt=pos.get("size_usdt", 0.0),
            size_abs=pos.get("size_abs", 0.0),
            confidence=pos.get("confidence", 0.0),
            weight=pos.get("weight", 0.0),
            expected_return=pos.get("expected_return"),
            expected_risk=pos.get("expected_risk"),
        )

    return AllocationResponse(
        capital=report.get("capital", 0.0),
        total_exposure=report.get("total_exposure", 0.0),
        net_exposure=report.get("net_exposure", 0.0),
        exposure_ratio=report.get("exposure_ratio", 0.0),
        n_active_positions=report.get("n_active_positions", 0),
        allocations=allocations,
    )


def get_portfolio_history(
    position_manager: Any,
    initial_capital: float,
    limit: int = 100,
) -> PortfolioHistoryResponse:
    """
    Build portfolio history from position data.

    Args:
        position_manager: PositionManager instance
        initial_capital: Initial capital
        limit: Maximum number of history points

    Returns:
        PortfolioHistoryResponse model
    """
    # Build history from closed positions + current state
    closed = position_manager.get_closed_positions(limit=limit)
    points: List[PortfolioHistoryPoint] = []

    running_pnl = 0.0
    for pos in closed:
        running_pnl += pos.realized_pnl
        points.append(PortfolioHistoryPoint(
            timestamp=pos.exit_time or pos.entry_time,
            equity=initial_capital + running_pnl,
            exposure=0.0,
            pnl=running_pnl,
        ))

    # Add current state as final point
    import time
    total_realized = position_manager.get_total_realized_pnl()
    total_unrealized = position_manager.get_total_unrealized_pnl()
    total_pnl_val = total_realized + total_unrealized
    current_equity = initial_capital + total_pnl_val

    points.append(PortfolioHistoryPoint(
        timestamp=int(time.time() * 1000),
        equity=current_equity,
        exposure=position_manager.get_total_exposure(),
        pnl=total_pnl_val,
    ))

    return PortfolioHistoryResponse(
        points=points[-limit:],
        interval="1h",
    )
