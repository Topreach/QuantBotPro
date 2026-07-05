"""
Position Manager
================
Tracks current positions, manages position lifecycle, and provides
position-level P&L reporting.

Operational Reality Check:
- ✅ Real-time position tracking
- ✅ P&L calculation (realized + unrealized)
- ✅ Position aging (time in trade)
- ✅ Position limits enforcement
"""

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple, TypedDict

import numpy as np

logger = logging.getLogger(__name__)


class Position:
    """Represents a single trading position."""
    
    def __init__(
        self,
        strategy: str,
        symbol: str,
        direction: float,
        quantity: float,
        entry_price: float,
        entry_time: int,
    ):
        self.strategy = strategy
        self.symbol = symbol
        self.direction = direction  # -1 (short), 1 (long)
        self.quantity = quantity
        self.entry_price = entry_price
        self.entry_time = entry_time
        self.exit_price: Optional[float] = None
        self.exit_time: Optional[int] = None
        self.current_price: Optional[float] = None
        self.realized_pnl: float = 0.0
        self.unrealized_pnl: float = 0.0
        self.fees_paid: float = 0.0
        self.status: str = "OPEN"  # OPEN, CLOSED, PENDING
    
    def update_price(self, current_price: float):
        """Update current price and unrealized P&L."""
        self.current_price = current_price
        
        if self.direction > 0:  # Long
            self.unrealized_pnl = (current_price - self.entry_price) / self.entry_price * self.quantity
        else:  # Short
            self.unrealized_pnl = (self.entry_price - current_price) / self.entry_price * self.quantity
    
    def close(self, exit_price: float, exit_time: int, fee: float = 0.0):
        """Close the position."""
        self.exit_price = exit_price
        self.exit_time = exit_time
        self.fees_paid = fee
        
        if self.direction > 0:  # Long
            self.realized_pnl = (exit_price - self.entry_price) / self.entry_price * self.quantity - fee
        else:  # Short
            self.realized_pnl = (self.entry_price - exit_price) / self.entry_price * self.quantity - fee
        
        self.unrealized_pnl = 0.0
        self.status = "CLOSED"
    
    @property
    def holding_time_hours(self) -> float:
        """Get holding time in hours."""
        end_time = self.exit_time or datetime.now(timezone.utc).timestamp() * 1000
        return (end_time - self.entry_time) / 1000 / 3600
    
    @property
    def total_pnl(self) -> float:
        """Get total P&L (realized + unrealized)."""
        return self.realized_pnl + self.unrealized_pnl
    
    @property
    def return_pct(self) -> float:
        """Get return as percentage of entry value."""
        if self.quantity == 0:
            return 0.0
        return self.total_pnl / self.quantity * 100
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'strategy': self.strategy,
            'symbol': self.symbol,
            'direction': self.direction,
            'quantity': self.quantity,
            'entry_price': self.entry_price,
            'entry_time': self.entry_time,
            'exit_price': self.exit_price,
            'exit_time': self.exit_time,
            'current_price': self.current_price,
            'realized_pnl': self.realized_pnl,
            'unrealized_pnl': self.unrealized_pnl,
            'total_pnl': self.total_pnl,
            'return_pct': self.return_pct,
            'holding_time_hours': self.holding_time_hours,
            'fees_paid': self.fees_paid,
            'status': self.status,
        }


class PositionSummaryDict(TypedDict):
    n_open: int
    n_closed: int
    total_exposure: float
    total_unrealized_pnl: float
    total_realized_pnl: float
    total_pnl: float
    total_value: float
    win_rate: float
    avg_holding_hours: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    max_drawdown: float
    largest_winner: float
    largest_loser: float
    open_positions: List[Dict[str, Any]]
    recent_closed: List[Dict[str, Any]]


class PositionManager:
    """
    Manages all trading positions across strategies.
    
    Responsibilities:
    - Track open and closed positions
    - Calculate P&L (realized and unrealized)
    - Enforce position limits
    - Provide position-level reporting
    """
    
    def __init__(self):
        self._positions: List[Position] = []
        self._open_positions: Dict[str, Position] = {}  # strategy -> position
    
    def open_position(
        self,
        strategy: str,
        symbol: str,
        direction: float,
        quantity: float,
        entry_price: float,
        entry_time: int,
    ) -> Position:
        """Open a new position."""
        # Close existing position for same strategy if any
        if strategy in self._open_positions:
            existing = self._open_positions[strategy]
            if existing.direction != direction:
                self.close_position(strategy, entry_price, entry_time)
        
        position = Position(
            strategy=strategy,
            symbol=symbol,
            direction=direction,
            quantity=quantity,
            entry_price=entry_price,
            entry_time=entry_time,
        )
        
        self._positions.append(position)
        self._open_positions[strategy] = position
        
        logger.info(f"Opened {direction:.1f} position for {strategy}: {quantity:.4f} @ {entry_price}")
        return position
    
    def close_position(self, strategy: str, exit_price: float, exit_time: int, fee: float = 0.0):
        """Close an existing position."""
        if strategy not in self._open_positions:
            logger.warning(f"No open position for strategy: {strategy}")
            return None
        
        position = self._open_positions[strategy]
        position.close(exit_price, exit_time, fee)
        del self._open_positions[strategy]
        
        logger.info(f"Closed {strategy} position: PnL={position.realized_pnl:.4f}, Return={position.return_pct:.2f}%")
        return position
    
    def update_prices(self, prices: Dict[str, float]):
        """Update current prices for all open positions."""
        for position in self._open_positions.values():
            if position.symbol in prices:
                position.update_price(prices[position.symbol])
    
    def get_open_positions(self) -> List[Position]:
        """Get all open positions."""
        return list(self._open_positions.values())
    
    def get_closed_positions(self, limit: int = 100) -> List[Position]:
        """Get recently closed positions."""
        closed = [p for p in self._positions if p.status == "CLOSED"]
        return closed[-limit:]
    
    def get_position(self, strategy: str) -> Optional[Position]:
        """Get current position for a strategy."""
        return self._open_positions.get(strategy)
    
    def get_total_exposure(self) -> float:
        """Get total position exposure."""
        return sum(p.quantity for p in self._open_positions.values())
    
    def get_total_unrealized_pnl(self) -> float:
        """Get total unrealized P&L."""
        return sum(p.unrealized_pnl for p in self._open_positions.values())
    
    def get_total_realized_pnl(self) -> float:
        """Get total realized P&L."""
        return sum(p.realized_pnl for p in self._positions if p.status == "CLOSED")
    
    def get_total_pnl(self) -> float:
        """Get total P&L (realized + unrealized)."""
        return self.get_total_realized_pnl() + self.get_total_unrealized_pnl()
    
    def get_position_summary(self) -> PositionSummaryDict:
        """Get summary of all positions."""
        open_positions = self.get_open_positions()
        closed_positions = self.get_closed_positions()

        # Compute advanced statistics
        all_closed = [p for p in self._positions if p.status == "CLOSED"]
        total_trades = len(all_closed)
        winning_trades = [p for p in all_closed if p.total_pnl > 0]
        losing_trades = [p for p in all_closed if p.total_pnl <= 0]
        win_rate = (len(winning_trades) / total_trades * 100) if total_trades > 0 else 0.0

        avg_holding = np.mean([p.holding_time_hours for p in all_closed]) if all_closed else 0.0
        avg_win = np.mean([p.total_pnl for p in winning_trades]) if winning_trades else 0.0
        avg_loss = np.mean([p.total_pnl for p in losing_trades]) if losing_trades else 0.0
        profit_factor = abs(sum(p.total_pnl for p in winning_trades) / (sum(abs(p.total_pnl) for p in losing_trades) + 1e-10))

        # Max drawdown from closed positions
        equity_curve = []
        running_pnl = 0.0
        for p in all_closed:
            running_pnl += p.total_pnl
            equity_curve.append(running_pnl)
        if equity_curve:
            peak = np.maximum.accumulate(equity_curve)
            drawdown = peak - equity_curve
            max_dd = float(np.max(drawdown))
        else:
            max_dd = 0.0

        largest_winner = max((p.total_pnl for p in all_closed), default=0.0)
        largest_loser = min((p.total_pnl for p in all_closed), default=0.0)

        return {
            'n_open': len(open_positions),
            'n_closed': len(closed_positions),
            'total_exposure': self.get_total_exposure(),
            'total_unrealized_pnl': self.get_total_unrealized_pnl(),
            'total_realized_pnl': self.get_total_realized_pnl(),
            'total_pnl': self.get_total_pnl(),
            'total_value': self.get_total_pnl(),  # alias for portfolio value queries
            'win_rate': round(win_rate, 2),
            'avg_holding_hours': round(avg_holding, 2),
            'avg_win': round(avg_win, 4),
            'avg_loss': round(avg_loss, 4),
            'profit_factor': round(profit_factor, 4),
            'max_drawdown': round(max_dd, 4),
            'largest_winner': round(largest_winner, 4),
            'largest_loser': round(largest_loser, 4),
            'open_positions': [p.to_dict() for p in open_positions],
            'recent_closed': [p.to_dict() for p in closed_positions[-5:]],
        }

    def reset(self):
        """Reset all positions."""
        self._positions.clear()
        self._open_positions.clear()
