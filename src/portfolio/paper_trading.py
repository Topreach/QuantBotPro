"""
Paper Trading Account
=====================
Manages virtual paper trading accounts with simulated capital allocation.
Each user gets 1,000 USDT of paper money to test the system in live
market conditions before committing real capital.

Key features:
- Virtual balance tracking (initial 1,000 USDT)
- Simulated position management (no real orders placed)
- Real-time P&L tracking using live market prices
- Performance metrics (win rate, Sharpe, max drawdown)
- Trade journal for review
- Reset capability to start fresh
"""

import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

_FALLBACK_DEFAULT_PAPER_CAPITAL = 1000.0  # 1,000 USDT fallback if not configured


@dataclass
class PaperPosition:
    """A simulated position in the paper trading account."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    strategy: str = ""
    symbol: str = ""
    direction: int = 1  # 1 = long, -1 = short
    quantity: float = 0.0
    entry_price: float = 0.0
    entry_time: float = 0.0  # Unix timestamp ms
    current_price: float = 0.0
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0
    status: str = "open"  # open, closed

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "strategy": self.strategy,
            "symbol": self.symbol,
            "direction": "long" if self.direction > 0 else "short",
            "quantity": self.quantity,
            "entry_price": self.entry_price,
            "entry_time": datetime.fromtimestamp(
                self.entry_time / 1000, tz=timezone.utc
            ).isoformat() if self.entry_time else None,
            "current_price": self.current_price,
            "unrealized_pnl": round(self.unrealized_pnl, 2),
            "realized_pnl": round(self.realized_pnl, 2),
            "status": self.status,
        }


@dataclass
class PaperTrade:
    """A completed paper trade record."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    strategy: str = ""
    symbol: str = ""
    direction: str = "long"
    entry_price: float = 0.0
    exit_price: float = 0.0
    quantity: float = 0.0
    pnl: float = 0.0
    pnl_pct: float = 0.0
    entry_time: float = 0.0
    exit_time: float = 0.0
    holding_period_hours: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "strategy": self.strategy,
            "symbol": self.symbol,
            "direction": self.direction,
            "entry_price": self.entry_price,
            "exit_price": self.exit_price,
            "quantity": self.quantity,
            "pnl": round(self.pnl, 2),
            "pnl_pct": round(self.pnl_pct, 4),
            "entry_time": datetime.fromtimestamp(
                self.entry_time / 1000, tz=timezone.utc
            ).isoformat() if self.entry_time else None,
            "exit_time": datetime.fromtimestamp(
                self.exit_time / 1000, tz=timezone.utc
            ).isoformat() if self.exit_time else None,
            "holding_period_hours": round(self.holding_period_hours, 2),
        }


class PaperTradingAccount:
    """
    A single paper trading account with virtual capital.

    Each user gets one account with 1,000 USDT paper money.
    Trades are simulated using real market prices but no real orders.
    """

    def __init__(
        self,
        user_id: str,
        initial_capital: float = _FALLBACK_DEFAULT_PAPER_CAPITAL,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.user_id = user_id
        self.initial_capital = initial_capital
        self._config = config or {}

        # Account state
        self.balance: float = initial_capital
        self.peak_balance: float = initial_capital
        self.positions: Dict[str, PaperPosition] = {}  # symbol -> position
        self.trade_history: List[PaperTrade] = []
        self.equity_curve: List[Dict[str, Any]] = []

        # Performance tracking
        self.total_trades: int = 0
        self.winning_trades: int = 0
        self.losing_trades: int = 0
        self.total_pnl: float = 0.0
        self.total_fees_paid: float = 0.0

        # Timestamps
        self.created_at: float = time.time()
        self.last_activity: float = self.created_at

        # Max records
        self._max_trades = self._config.get("max_trade_history", 500)
        self._max_equity_points = self._config.get("max_equity_points", 10000)

        logger.info(
            "Paper account created for user %s with %.2f USDT capital",
            user_id, initial_capital,
        )

    # ── Properties ──────────────────────────────────────────────

    @property
    def equity(self) -> float:
        """Total equity = balance + unrealized P&L from all open positions."""
        unrealized = sum(p.unrealized_pnl for p in self.positions.values())
        return self.balance + unrealized

    @property
    def exposure(self) -> float:
        """Total notional exposure across all positions."""
        total = 0.0
        for p in self.positions.values():
            total += p.quantity * p.current_price
        return total

    @property
    def exposure_pct(self) -> float:
        """Exposure as percentage of equity."""
        eq = self.equity
        if eq <= 0:
            return 0.0
        return self.exposure / eq

    @property
    def unrealized_pnl(self) -> float:
        """Total unrealized P&L."""
        return sum(p.unrealized_pnl for p in self.positions.values())

    @property
    def total_return_pct(self) -> float:
        """Total return as percentage of initial capital."""
        if self.initial_capital <= 0:
            return 0.0
        return (self.equity - self.initial_capital) / self.initial_capital * 100

    @property
    def open_position_count(self) -> int:
        """Number of open positions."""
        return len(self.positions)

    # ── Position Management ─────────────────────────────────────

    def open_position(
        self,
        strategy: str,
        symbol: str,
        direction: int,
        quantity: float,
        entry_price: float,
    ) -> Optional[PaperPosition]:
        """
        Open a new simulated position.

        Args:
            strategy: Strategy name that generated the signal
            symbol: Trading pair (e.g., BTC/USDT)
            direction: 1 for long, -1 for short
            quantity: Position size in base currency units
            entry_price: Entry price in quote currency

        Returns:
            PaperPosition if successful, None if insufficient balance
        """
        # Calculate cost including estimated fees (0.1% taker)
        notional = quantity * entry_price
        fee = notional * 0.001  # 0.1% taker fee

        # Check if we have enough balance (only for longs; shorts use margin)
        if direction > 0:
            total_cost = notional + fee
            if total_cost > self.balance:
                logger.warning(
                    "Insufficient paper balance for %s %s: need %.2f USDT, have %.2f USDT",
                    strategy, symbol, total_cost, self.balance,
                )
                return None

            self.balance -= total_cost
        else:
            # Shorts: reserve margin (10% of notional)
            margin = notional * 0.1 + fee
            if margin > self.balance:
                logger.warning(
                    "Insufficient paper margin for short %s %s: need %.2f USDT, have %.2f USDT",
                    strategy, symbol, margin, self.balance,
                )
                return None
            self.balance -= margin

        self.total_fees_paid += fee

        position = PaperPosition(
            strategy=strategy,
            symbol=symbol,
            direction=direction,
            quantity=quantity,
            entry_price=entry_price,
            entry_time=int(time.time() * 1000),
            current_price=entry_price,
        )

        # Close existing position in same symbol if any
        if symbol in self.positions:
            self.close_position(symbol, entry_price)

        self.positions[symbol] = position
        self.last_activity = time.time()

        logger.debug(
            "Paper position opened: %s %s %s x%.4f @ %.2f USDT",
            strategy, symbol, "LONG" if direction > 0 else "SHORT",
            quantity, entry_price,
        )

        return position

    def close_position(self, symbol: str, exit_price: float) -> Optional[PaperPosition]:
        """
        Close an open position and realize P&L.

        Args:
            symbol: Trading pair to close
            exit_price: Exit price

        Returns:
            The closed PaperPosition, or None if no position exists
        """
        position = self.positions.pop(symbol, None)
        if not position:
            return None

        # Calculate realized P&L
        if position.direction > 0:
            pnl = (exit_price - position.entry_price) * position.quantity
        else:
            pnl = (position.entry_price - exit_price) * position.quantity

        # Subtract exit fee
        exit_notional = position.quantity * exit_price
        exit_fee = exit_notional * 0.001
        pnl -= exit_fee
        self.total_fees_paid += exit_fee

        # Update balance
        if position.direction > 0:
            # Long: return was deducted from balance, now add back proceeds
            self.balance += position.quantity * exit_price - exit_fee
        else:
            # Short: margin was reserved, now return it + P&L
            margin = position.quantity * position.entry_price * 0.1
            self.balance += margin + pnl

        position.current_price = exit_price
        position.unrealized_pnl = 0.0
        position.realized_pnl = pnl
        position.status = "closed"

        # Record trade
        holding_hours = (time.time() - position.entry_time / 1000) / 3600
        pnl_pct = pnl / (position.quantity * position.entry_price) if position.quantity * position.entry_price > 0 else 0

        trade = PaperTrade(
            strategy=position.strategy,
            symbol=symbol,
            direction="long" if position.direction > 0 else "short",
            entry_price=position.entry_price,
            exit_price=exit_price,
            quantity=position.quantity,
            pnl=pnl,
            pnl_pct=pnl_pct,
            entry_time=position.entry_time,
            exit_time=int(time.time() * 1000),
            holding_period_hours=holding_hours,
        )

        self.trade_history.append(trade)
        self.total_trades += 1
        self.total_pnl += pnl

        if pnl > 0:
            self.winning_trades += 1
        else:
            self.losing_trades += 1

        # Trim history
        if len(self.trade_history) > self._max_trades:
            self.trade_history = self.trade_history[-self._max_trades:]

        self.last_activity = time.time()

        logger.debug(
            "Paper position closed: %s %s PnL=%.2f USDT (%.2f%%)",
            symbol, position.strategy, pnl, pnl_pct * 100,
        )

        return position

    def update_prices(self, prices: Dict[str, float]):
        """
        Update current prices for all open positions and recalculate unrealized P&L.

        Args:
            prices: Dict mapping symbol -> current price
        """
        for symbol, position in self.positions.items():
            price = prices.get(symbol)
            if price is None:
                continue

            position.current_price = price

            if position.direction > 0:
                position.unrealized_pnl = (price - position.entry_price) * position.quantity
            else:
                position.unrealized_pnl = (position.entry_price - price) * position.quantity

        # Track equity curve
        self.equity_curve.append({
            "timestamp": time.time(),
            "equity": self.equity,
            "balance": self.balance,
            "unrealized_pnl": self.unrealized_pnl,
        })

        # Update peak for drawdown calculation
        if self.equity > self.peak_balance:
            self.peak_balance = self.equity

        # Trim equity curve
        if len(self.equity_curve) > self._max_equity_points:
            self.equity_curve = self.equity_curve[-self._max_equity_points:]

    # ── Performance Metrics ─────────────────────────────────────

    def get_performance(self) -> Dict[str, Any]:
        """Get comprehensive performance metrics."""
        win_rate = 0.0
        if self.total_trades > 0:
            win_rate = self.winning_trades / self.total_trades * 100

        # Sharpe ratio (using daily returns from equity curve)
        sharpe = 0.0
        if len(self.equity_curve) > 1:
            equity_values = [e["equity"] for e in self.equity_curve]
            returns = np.diff(equity_values) / equity_values[:-1]
            if len(returns) > 1 and np.std(returns) > 0:
                sharpe = float(np.mean(returns) / np.std(returns) * np.sqrt(365 * 24 * 60))  # annualized

        # Max drawdown
        max_dd = 0.0
        if len(self.equity_curve) > 1:
            equity_values = [e["equity"] for e in self.equity_curve]
            peak = equity_values[0]
            for v in equity_values:
                if v > peak:
                    peak = v
                dd = (peak - v) / peak if peak > 0 else 0
                if dd > max_dd:
                    max_dd = dd

        # Average trade P&L
        avg_trade_pnl = 0.0
        if self.total_trades > 0:
            avg_trade_pnl = self.total_pnl / self.total_trades

        # Profit factor
        profit_factor = 0.0
        if self.total_trades > 0:
            gross_profit = sum(
                t.pnl for t in self.trade_history if t.pnl > 0
            )
            gross_loss = abs(sum(
                t.pnl for t in self.trade_history if t.pnl < 0
            ))
            if gross_loss > 0:
                profit_factor = gross_profit / gross_loss
            elif gross_profit > 0:
                profit_factor = float("inf")

        return {
            "initial_capital": self.initial_capital,
            "current_balance": round(self.balance, 2),
            "equity": round(self.equity, 2),
            "unrealized_pnl": round(self.unrealized_pnl, 2),
            "total_return_pct": round(self.total_return_pct, 2),
            "total_pnl": round(self.total_pnl, 2),
            "total_fees_paid": round(self.total_fees_paid, 2),
            "open_positions": self.open_position_count,
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "losing_trades": self.losing_trades,
            "win_rate_pct": round(win_rate, 2),
            "avg_trade_pnl": round(avg_trade_pnl, 2),
            "profit_factor": round(profit_factor, 2) if profit_factor != float("inf") else None,
            "sharpe_ratio": round(sharpe, 4),
            "max_drawdown_pct": round(max_dd * 100, 2),
            "exposure": round(self.exposure, 2),
            "exposure_pct": round(self.exposure_pct * 100, 2),
            "peak_balance": round(self.peak_balance, 2),
            "created_at": datetime.fromtimestamp(
                self.created_at, tz=timezone.utc
            ).isoformat(),
            "last_activity": datetime.fromtimestamp(
                self.last_activity, tz=timezone.utc
            ).isoformat(),
        }

    def get_positions(self) -> List[Dict[str, Any]]:
        """Get all open positions."""
        return [p.to_dict() for p in self.positions.values()]

    def get_trade_history(
        self, limit: int = 50, offset: int = 0
    ) -> List[Dict[str, Any]]:
        """Get trade history with pagination."""
        trades = self.trade_history[-offset - limit:-offset] if offset > 0 else self.trade_history[-limit:]
        return [t.to_dict() for t in trades]

    def get_equity_curve(self, limit: int = 1000) -> List[Dict[str, Any]]:
        """Get equity curve data points."""
        points = self.equity_curve[-limit:] if limit > 0 else self.equity_curve
        return [
            {
                "timestamp": datetime.fromtimestamp(
                    p["timestamp"], tz=timezone.utc
                ).isoformat(),
                "equity": round(p["equity"], 2),
                "balance": round(p["balance"], 2),
                "unrealized_pnl": round(p["unrealized_pnl"], 2),
            }
            for p in points
        ]

    def reset(self, new_capital: Optional[float] = None):
        """
        Reset the account to initial state.

        Args:
            new_capital: Optional new initial capital (default: 1,000 USDT)
        """
        self.initial_capital = new_capital or _FALLBACK_DEFAULT_PAPER_CAPITAL
        self.balance = self.initial_capital
        self.peak_balance = self.initial_capital
        self.positions.clear()
        self.trade_history.clear()
        self.equity_curve.clear()
        self.total_trades = 0
        self.winning_trades = 0
        self.losing_trades = 0
        self.total_pnl = 0.0
        self.total_fees_paid = 0.0
        self.created_at = time.time()
        self.last_activity = self.created_at

        logger.info("Paper account reset for user %s with %.2f USDT", self.user_id, self.initial_capital)

    def to_dict(self) -> Dict[str, Any]:
        """Get full account summary."""
        return {
            "user_id": self.user_id,
            "performance": self.get_performance(),
            "open_positions": self.get_positions(),
            "recent_trades": self.get_trade_history(limit=10),
        }


class PaperTradingManager:
    """
    Manages all paper trading accounts across users.
    Provides a centralized registry and lifecycle management.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._config = config or {}
        self._accounts: Dict[str, PaperTradingAccount] = {}
        self._default_capital = self._config.get(
            "default_capital", _FALLBACK_DEFAULT_PAPER_CAPITAL
        )

    def get_or_create_account(self, user_id: str) -> PaperTradingAccount:
        """Get existing account or create a new one for the user."""
        if user_id not in self._accounts:
            self._accounts[user_id] = PaperTradingAccount(
                user_id=user_id,
                initial_capital=self._default_capital,
                config=self._config,
            )
            logger.info("Created paper trading account for user %s", user_id)
        return self._accounts[user_id]

    def get_account(self, user_id: str) -> Optional[PaperTradingAccount]:
        """Get existing account for a user."""
        return self._accounts.get(user_id)

    def reset_account(self, user_id: str) -> bool:
        """Reset a user's paper account."""
        account = self._accounts.get(user_id)
        if account:
            account.reset()
            return True
        return False

    def delete_account(self, user_id: str) -> bool:
        """Delete a user's paper account."""
        return self._accounts.pop(user_id, None) is not None

    def update_all_prices(self, prices: Dict[str, float]):
        """Update prices for all accounts."""
        for account in self._accounts.values():
            account.update_prices(prices)

    def get_all_accounts_summary(self) -> List[Dict[str, Any]]:
        """Get summary of all paper accounts."""
        return [
            {
                "user_id": uid,
                "equity": round(acc.equity, 2),
                "total_return_pct": round(acc.total_return_pct, 2),
                "open_positions": acc.open_position_count,
                "total_trades": acc.total_trades,
                "win_rate_pct": round(
                    acc.winning_trades / acc.total_trades * 100 if acc.total_trades > 0 else 0, 2
                ),
                "last_activity": datetime.fromtimestamp(
                    acc.last_activity, tz=timezone.utc
                ).isoformat(),
            }
            for uid, acc in self._accounts.items()
        ]

    def get_stats(self) -> Dict[str, Any]:
        """Get manager-level statistics."""
        total_accounts = len(self._accounts)
        if total_accounts == 0:
            return {
                "total_accounts": 0,
                "total_equity": 0.0,
                "total_trades": 0,
                "total_open_positions": 0,
                "avg_return_pct": 0.0,
                "avg_win_rate_pct": 0.0,
            }

        total_equity = sum(acc.equity for acc in self._accounts.values())
        total_trades = sum(acc.total_trades for acc in self._accounts.values())
        total_positions = sum(acc.open_position_count for acc in self._accounts.values())
        avg_return = np.mean([acc.total_return_pct for acc in self._accounts.values()])
        avg_win_rate = np.mean([
            acc.winning_trades / acc.total_trades * 100 if acc.total_trades > 0 else 0
            for acc in self._accounts.values()
        ])

        return {
            "total_accounts": total_accounts,
            "total_equity": round(total_equity, 2),
            "total_trades": total_trades,
            "total_open_positions": total_positions,
            "avg_return_pct": round(float(avg_return), 2),
            "avg_win_rate_pct": round(float(avg_win_rate), 2),
        }
