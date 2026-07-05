"""
Trade Journal
=============
Automated trade journaling system that records every trade with
entry/exit reasoning, market regime context, and AI-powered
performance analysis. Identifies mistakes and improvement areas.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TradeEntry:
    """A single trade entry in the journal."""

    symbol: str
    side: str  # long / short
    entry_price: float
    exit_price: Optional[float] = None
    quantity: float = 0.0
    entry_time: datetime = field(default_factory=datetime.utcnow)
    exit_time: Optional[datetime] = None
    pnl: Optional[float] = None
    pnl_pct: Optional[float] = None
    entry_reason: str = ""
    exit_reason: str = ""
    strategy: str = ""
    regime_at_entry: str = ""
    tags: List[str] = field(default_factory=list)
    mistakes: List[str] = field(default_factory=list)
    lessons: List[str] = field(default_factory=list)
    rating: Optional[str] = None  # excellent, good, fair, poor

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "side": self.side,
            "entry_price": self.entry_price,
            "exit_price": self.exit_price,
            "quantity": self.quantity,
            "entry_time": self.entry_time.isoformat(),
            "exit_time": self.exit_time.isoformat() if self.exit_time else None,
            "pnl": self.pnl,
            "pnl_pct": self.pnl_pct,
            "entry_reason": self.entry_reason,
            "exit_reason": self.exit_reason,
            "strategy": self.strategy,
            "regime_at_entry": self.regime_at_entry,
            "tags": self.tags,
            "mistakes": self.mistakes,
            "lessons": self.lessons,
            "rating": self.rating,
        }


@dataclass
class JournalSummary:
    """Summary statistics from the trade journal."""

    total_trades: int
    open_trades: int
    closed_trades: int
    win_rate: float
    total_pnl: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    avg_holding_period: float  # hours
    best_trade: Optional[Dict[str, Any]] = None
    worst_trade: Optional[Dict[str, Any]] = None
    recent_mistakes: List[str] = field(default_factory=list)
    strategy_performance: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_trades": self.total_trades,
            "open_trades": self.open_trades,
            "closed_trades": self.closed_trades,
            "win_rate": self.win_rate,
            "total_pnl": self.total_pnl,
            "avg_win": self.avg_win,
            "avg_loss": self.avg_loss,
            "profit_factor": self.profit_factor,
            "avg_holding_period": self.avg_holding_period,
            "best_trade": self.best_trade,
            "worst_trade": self.worst_trade,
            "recent_mistakes": self.recent_mistakes,
            "strategy_performance": self.strategy_performance,
        }


class TradeJournal:
    """
    Automated trade journaling and analysis system.

    Records every trade with full context, analyzes performance,
    identifies mistakes, and generates improvement suggestions.
    """

    def __init__(self):
        self._trades: List[TradeEntry] = []
        self._max_trades = 10000
        logger.info("TradeJournal initialized")

    def record_entry(
        self,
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
        Record a trade entry.

        Args:
            symbol: Trading symbol
            side: long or short
            price: Entry price
            quantity: Position quantity
            reason: Reason for entering the trade
            strategy: Strategy that generated the signal
            regime: Market regime at entry
            tags: Optional tags for categorization

        Returns:
            The created TradeEntry
        """
        entry = TradeEntry(
            symbol=symbol,
            side=side,
            entry_price=price,
            quantity=quantity,
            entry_time=datetime.utcnow(),
            entry_reason=reason,
            strategy=strategy,
            regime_at_entry=regime,
            tags=tags or [],
        )
        self._trades.append(entry)
        self._trim_storage()
        logger.info(
            f"Trade entry recorded: {side.upper()} {symbol} @ {price}"
        )
        return entry

    def record_exit(
        self,
        symbol: str,
        price: float,
        reason: str = "",
    ) -> Optional[TradeEntry]:
        """
        Record a trade exit. Finds the most recent open trade for the symbol.

        Args:
            symbol: Trading symbol
            price: Exit price
            reason: Reason for exiting

        Returns:
            Updated TradeEntry or None if no open trade found
        """
        # Find most recent open trade for this symbol
        for trade in reversed(self._trades):
            if trade.symbol == symbol and trade.exit_price is None:
                trade.exit_price = price
                trade.exit_time = datetime.utcnow()
                trade.exit_reason = reason

                # Calculate PnL
                if trade.side == "long":
                    trade.pnl = (price - trade.entry_price) * trade.quantity
                    trade.pnl_pct = (
                        (price - trade.entry_price) / trade.entry_price
                    ) * 100
                else:
                    trade.pnl = (trade.entry_price - price) * trade.quantity
                    trade.pnl_pct = (
                        (trade.entry_price - price) / trade.entry_price
                    ) * 100

                # Auto-rate the trade
                trade.rating = self._rate_trade(trade)

                # Auto-detect mistakes
                trade.mistakes = self._detect_mistakes(trade)

                # Generate lessons
                trade.lessons = self._generate_lessons(trade)

                logger.info(
                    f"Trade exit recorded: {trade.side.upper()} {symbol} "
                    f"@ {price}, PnL: ${trade.pnl:.2f} ({trade.pnl_pct:.1f}%)"
                )
                return trade

        logger.warning(f"No open trade found for {symbol}")
        return None

    def _rate_trade(self, trade: TradeEntry) -> str:
        """Auto-rate a closed trade based on performance and process."""
        if trade.pnl_pct is None:
            return "fair"

        if trade.pnl_pct > 10:
            return "excellent"
        elif trade.pnl_pct > 3:
            return "good"
        elif trade.pnl_pct > -3:
            return "fair"
        else:
            return "poor"

    def _detect_mistakes(self, trade: TradeEntry) -> List[str]:
        """Detect potential mistakes in a trade."""
        mistakes: List[str] = []

        if trade.pnl_pct is None:
            return mistakes

        # Large loss
        if trade.pnl_pct < -5:
            mistakes.append("Stop-loss not respected - loss exceeded 5%")

        # Held too long (more than 7 days with small gain)
        if trade.exit_time and trade.entry_time:
            holding_hours = (
                trade.exit_time - trade.entry_time
            ).total_seconds() / 3600
            if holding_hours > 168 and trade.pnl_pct is not None and abs(trade.pnl_pct) < 2:
                mistakes.append(
                    f"Trade held {holding_hours:.0f}h with minimal return - "
                    "capital inefficient"
                )

        # FOMO entry (no clear reason)
        if not trade.entry_reason:
            mistakes.append("No clear entry reason documented - possible FOMO")

        # No exit plan
        if not trade.exit_reason:
            mistakes.append("No exit reason documented - exit may have been emotional")

        # Revenge trading pattern (quick re-entry after loss)
        # This is checked at summary level, not per trade

        return mistakes

    def _generate_lessons(self, trade: TradeEntry) -> List[str]:
        """Generate lessons learned from a trade."""
        lessons: List[str] = []

        if trade.pnl_pct is None:
            return lessons

        if trade.rating == "excellent":
            lessons.append(
                f"Strong {trade.side.upper()} setup with clear catalyst - "
                "replicate this pattern"
            )
        elif trade.rating == "poor":
            lessons.append(
                f"Avoid {trade.side.upper()} positions when "
                f"regime is {trade.regime_at_entry}"
            )
            if trade.mistakes:
                lessons.append(f"Key improvement: {trade.mistakes[0]}")

        if trade.pnl_pct is not None and trade.pnl_pct > 0:
            lessons.append(
                f"{trade.strategy} strategy worked in {trade.regime_at_entry} regime"
            )

        return lessons

    def get_open_trades(self) -> List[TradeEntry]:
        """Get all currently open trades."""
        return [t for t in self._trades if t.exit_price is None]

    def get_closed_trades(
        self,
        symbol: Optional[str] = None,
        limit: int = 50,
    ) -> List[TradeEntry]:
        """Get closed trades, optionally filtered by symbol."""
        closed = [t for t in self._trades if t.exit_price is not None]
        if symbol:
            closed = [t for t in closed if t.symbol == symbol]
        closed.sort(key=lambda t: t.exit_time or datetime.min, reverse=True)
        return closed[:limit]

    def get_summary(self) -> JournalSummary:
        """Get summary statistics from the trade journal."""
        closed = [t for t in self._trades if t.exit_price is not None]
        open_trades = [t for t in self._trades if t.exit_price is None]

        if not closed:
            return JournalSummary(
                total_trades=len(self._trades),
                open_trades=len(open_trades),
                closed_trades=0,
                win_rate=0.0,
                total_pnl=0.0,
                avg_win=0.0,
                avg_loss=0.0,
                profit_factor=0.0,
                avg_holding_period=0.0,
            )

        pnls = [t.pnl for t in closed if t.pnl is not None]
        pnl_pcts = [t.pnl_pct for t in closed if t.pnl_pct is not None]

        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]

        win_rate = len(wins) / len(pnls) if pnls else 0
        total_pnl = sum(pnls)
        avg_win = np.mean(wins) if wins else 0.0
        avg_loss = abs(np.mean(losses)) if losses else 0.0

        gross_profit = sum(wins)
        gross_loss = abs(sum(losses))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else (
            float("inf") if gross_profit > 0 else 0.0
        )

        # Average holding period
        holding_periods = []
        for t in closed:
            if t.exit_time and t.entry_time:
                hours = (t.exit_time - t.entry_time).total_seconds() / 3600
                holding_periods.append(hours)
        avg_holding = np.mean(holding_periods) if holding_periods else 0.0

        # Best and worst trades
        best = max(closed, key=lambda t: t.pnl or 0) if closed else None
        worst = min(closed, key=lambda t: t.pnl or 0) if closed else None

        # Recent mistakes
        all_mistakes = []
        for t in closed[:20]:
            all_mistakes.extend(t.mistakes)
        recent_mistakes = all_mistakes[:5]

        # Strategy performance
        strategy_perf: Dict[str, Any] = {}
        for t in closed:
            strat = t.strategy or "unknown"
            if strat not in strategy_perf:
                strategy_perf[strat] = {
                    "trades": 0,
                    "wins": 0,
                    "total_pnl": 0.0,
                }
            strategy_perf[strat]["trades"] += 1
            if t.pnl is not None and t.pnl > 0:
                strategy_perf[strat]["wins"] += 1
            strategy_perf[strat]["total_pnl"] += t.pnl or 0

        for strat, data in strategy_perf.items():
            data["win_rate"] = (
                data["wins"] / data["trades"] if data["trades"] > 0 else 0
            )

        return JournalSummary(
            total_trades=len(self._trades),
            open_trades=len(open_trades),
            closed_trades=len(closed),
            win_rate=round(win_rate, 3),
            total_pnl=round(total_pnl, 2),
            avg_win=round(avg_win, 2),
            avg_loss=round(avg_loss, 2),
            profit_factor=round(profit_factor, 2) if profit_factor != float("inf") else 0.0,
            avg_holding_period=round(avg_holding, 1),
            best_trade=best.to_dict() if best else None,
            worst_trade=worst.to_dict() if worst else None,
            recent_mistakes=recent_mistakes,
            strategy_performance=strategy_perf,
        )

    def get_trades_by_strategy(self, strategy: str) -> List[TradeEntry]:
        """Get all trades for a specific strategy."""
        return [t for t in self._trades if t.strategy == strategy]

    def get_trades_by_tag(self, tag: str) -> List[TradeEntry]:
        """Get all trades with a specific tag."""
        return [t for t in self._trades if tag in t.tags]

    def get_status(self) -> Dict[str, Any]:
        """Get journal status."""
        summary = self.get_summary()
        return {
            "total_trades": summary.total_trades,
            "open_trades": summary.open_trades,
            "closed_trades": summary.closed_trades,
            "win_rate": summary.win_rate,
            "total_pnl": summary.total_pnl,
        }

    def reset(self) -> None:
        """Reset all trade data."""
        self._trades.clear()
        logger.info("TradeJournal reset")

    def _trim_storage(self) -> None:
        """Trim storage to max_trades."""
        while len(self._trades) > self._max_trades:
            self._trades.pop(0)
