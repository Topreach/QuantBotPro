"""
Order Flow Analyzer
====================
Analyzes market microstructure order flow to detect:
- Order flow imbalance (buying vs selling pressure)
- Trade direction classification (tick rule, quote rule, LR)
- Volume-weighted order flow metrics
- Cumulative delta and order flow divergence
- Aggressor detection (maker vs taker)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class TradeDirection(Enum):
    """Direction of a trade (aggressor side)."""
    BUY = "buy"
    SELL = "sell"
    NEUTRAL = "neutral"


@dataclass
class OrderFlowImbalance:
    """Order flow imbalance metrics."""
    timestamp: datetime
    symbol: str
    buy_volume: float
    sell_volume: float
    net_volume: float  # buy - sell
    imbalance_ratio: float  # (buy - sell) / (buy + sell), range [-1, 1]
    buy_trades: int
    sell_trades: int
    total_trades: int
    avg_trade_size_buy: float
    avg_trade_size_sell: float
    cumulative_delta: float  # Running total of net volume
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "symbol": self.symbol,
            "buy_volume": self.buy_volume,
            "sell_volume": self.sell_volume,
            "net_volume": self.net_volume,
            "imbalance_ratio": self.imbalance_ratio,
            "buy_trades": self.buy_trades,
            "sell_trades": self.sell_trades,
            "total_trades": self.total_trades,
            "avg_trade_size_buy": self.avg_trade_size_buy,
            "avg_trade_size_sell": self.avg_trade_size_sell,
            "cumulative_delta": self.cumulative_delta,
        }


class OrderFlowAnalyzer:
    """
    Real-time order flow analysis for market microstructure signals.
    
    Features:
    - Trade direction classification (tick rule, quote rule, LR)
    - Order flow imbalance computation
    - Cumulative delta tracking
    - Volume-weighted order flow metrics
    - Order flow divergence detection
    - Microstructure alpha signals
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._config = config or {}
        
        # Classification method
        self._classification_method = self._config.get(
            "classification_method", "hybrid"
        )  # tick_rule, quote_rule, lr, hybrid
        
        # Window sizes
        self._imbalance_window = self._config.get("imbalance_window", 100)  # ticks
        self._delta_window = self._config.get("delta_window", 1000)  # ticks
        
        # Internal state
        self._trades: List[Dict[str, Any]] = []
        self._cumulative_delta: float = 0.0
        self._last_price: Optional[float] = None
        self._max_records = self._config.get("max_records", 10000)
        
        # Running statistics
        self._imbalances: List[OrderFlowImbalance] = []

    def process_trade(
        self,
        price: float,
        volume: float,
        timestamp: datetime,
        bid: Optional[float] = None,
        ask: Optional[float] = None,
        trade_id: Optional[str] = None,
    ) -> OrderFlowImbalance:
        """
        Process a single trade and update order flow metrics.
        
        Args:
            price: Trade price
            volume: Trade volume (in base currency)
            timestamp: Trade timestamp
            bid: Current best bid price (for quote rule)
            ask: Current best ask price (for quote rule)
            trade_id: Optional trade identifier
            
        Returns:
            Updated OrderFlowImbalance
        """
        # Classify trade direction
        direction = self._classify_trade(price, bid, ask)
        
        # Store trade
        trade = {
            "price": price,
            "volume": volume,
            "timestamp": timestamp,
            "direction": direction.value,
            "trade_id": trade_id or len(self._trades),
        }
        self._trades.append(trade)
        self._last_price = price
        
        # Update cumulative delta
        if direction == TradeDirection.BUY:
            self._cumulative_delta += volume
        elif direction == TradeDirection.SELL:
            self._cumulative_delta -= volume
        
        # Compute imbalance over window
        imbalance = self._compute_imbalance()
        if imbalance:
            self._imbalances.append(imbalance)
        
        self._trim_storage()
        return imbalance

    def _classify_trade(
        self, price: float, bid: Optional[float], ask: Optional[float]
    ) -> TradeDirection:
        """
        Classify trade direction using the specified method.
        
        Tick Rule: Trade at higher price than last = buy, lower = sell
        Quote Rule: Trade at ask = buy, at bid = sell
        LR (Lee-Ready): Use quote rule if inside spread, else tick rule
        """
        if self._classification_method == "tick_rule":
            return self._tick_rule(price)
        elif self._classification_method == "quote_rule":
            return self._quote_rule(price, bid, ask)
        elif self._classification_method == "lr":
            return self._lee_ready(price, bid, ask)
        else:  # hybrid
            return self._hybrid_classification(price, bid, ask)

    def _tick_rule(self, price: float) -> TradeDirection:
        """Classify using tick test (price movement)."""
        if self._last_price is None:
            return TradeDirection.NEUTRAL
        
        if price > self._last_price:
            return TradeDirection.BUY
        elif price < self._last_price:
            return TradeDirection.SELL
        else:
            # Zero tick: check previous trade
            for trade in reversed(self._trades[-5:]):
                if trade["price"] > price:
                    return TradeDirection.SELL
                elif trade["price"] < price:
                    return TradeDirection.BUY
            return TradeDirection.NEUTRAL

    def _quote_rule(
        self, price: float, bid: Optional[float], ask: Optional[float]
    ) -> TradeDirection:
        """Classify using quote rule (relative to bid/ask)."""
        if bid is None or ask is None:
            return self._tick_rule(price)
        
        if price >= ask:
            return TradeDirection.BUY
        elif price <= bid:
            return TradeDirection.SELL
        else:
            return TradeDirection.NEUTRAL

    def _lee_ready(
        self, price: float, bid: Optional[float], ask: Optional[float]
    ) -> TradeDirection:
        """Lee-Ready classification: quote rule if inside spread, else tick rule."""
        if bid is not None and ask is not None:
            mid = (bid + ask) / 2
            spread = ask - bid
            
            if abs(price - mid) < spread * 0.3:
                # Inside spread: use tick rule
                return self._tick_rule(price)
            else:
                # Near bid or ask: use quote rule
                return self._quote_rule(price, bid, ask)
        
        return self._tick_rule(price)

    def _hybrid_classification(
        self, price: float, bid: Optional[float], ask: Optional[float]
    ) -> TradeDirection:
        """
        Hybrid classification combining multiple methods.
        Uses majority vote from tick rule, quote rule, and LR.
        """
        votes = []
        
        # Tick rule vote
        tick = self._tick_rule(price)
        if tick != TradeDirection.NEUTRAL:
            votes.append(tick)
        
        # Quote rule vote
        quote = self._quote_rule(price, bid, ask)
        if quote != TradeDirection.NEUTRAL:
            votes.append(quote)
        
        # LR vote
        lr = self._lee_ready(price, bid, ask)
        if lr != TradeDirection.NEUTRAL:
            votes.append(lr)
        
        if not votes:
            return TradeDirection.NEUTRAL
        
        # Majority vote
        buy_votes = sum(1 for v in votes if v == TradeDirection.BUY)
        sell_votes = sum(1 for v in votes if v == TradeDirection.SELL)
        
        if buy_votes > sell_votes:
            return TradeDirection.BUY
        elif sell_votes > buy_votes:
            return TradeDirection.SELL
        else:
            return TradeDirection.NEUTRAL

    def _compute_imbalance(self) -> Optional[OrderFlowImbalance]:
        """Compute order flow imbalance over the window."""
        if len(self._trades) < 2:
            return None
        
        window_trades = self._trades[-self._imbalance_window:]
        
        buy_trades = [t for t in window_trades if t["direction"] == "buy"]
        sell_trades = [t for t in window_trades if t["direction"] == "sell"]
        
        buy_volume = sum(t["volume"] for t in buy_trades)
        sell_volume = sum(t["volume"] for t in sell_trades)
        total_volume = buy_volume + sell_volume
        
        if total_volume == 0:
            return None
        
        imbalance_ratio = (buy_volume - sell_volume) / total_volume
        
        return OrderFlowImbalance(
            timestamp=window_trades[-1]["timestamp"],
            symbol="",
            buy_volume=buy_volume,
            sell_volume=sell_volume,
            net_volume=buy_volume - sell_volume,
            imbalance_ratio=imbalance_ratio,
            buy_trades=len(buy_trades),
            sell_trades=len(sell_trades),
            total_trades=len(window_trades),
            avg_trade_size_buy=buy_volume / len(buy_trades) if buy_trades else 0,
            avg_trade_size_sell=sell_volume / len(sell_trades) if sell_trades else 0,
            cumulative_delta=self._cumulative_delta,
        )

    def get_order_flow_signal(self) -> Dict[str, Any]:
        """
        Generate a trading signal from order flow analysis.
        
        Positive signal = buying pressure (bullish)
        Negative signal = selling pressure (bearish)
        """
        if not self._imbalances:
            return {"signal": 0.0, "strength": 0.0, "direction": "neutral"}
        
        recent = self._imbalances[-min(len(self._imbalances), 10):]
        
        # Weighted average imbalance (more recent = higher weight)
        weights = np.linspace(0.5, 1.0, len(recent))
        avg_imbalance = np.average(
            [i.imbalance_ratio for i in recent], weights=weights
        )
        
        # Signal strength based on consistency
        imbalance_values = [i.imbalance_ratio for i in recent]
        consistency = 1.0 - np.std(imbalance_values)
        strength = abs(avg_imbalance) * consistency
        
        # Direction
        if avg_imbalance > 0.2:
            direction = "bullish"
        elif avg_imbalance < -0.2:
            direction = "bearish"
        else:
            direction = "neutral"
        
        return {
            "signal": float(avg_imbalance),
            "strength": float(min(strength, 1.0)),
            "direction": direction,
            "cumulative_delta": self._cumulative_delta,
            "n_observations": len(recent),
        }

    def get_volume_weighted_order_flow(self) -> Dict[str, Any]:
        """
        Compute volume-weighted order flow metrics.
        Large trades get higher weight than small trades.
        """
        if not self._trades:
            return {"vwap_buy": 0, "vwap_sell": 0, "ratio": 0}
        
        window = self._trades[-self._imbalance_window:]
        
        buy_trades = [t for t in window if t["direction"] == "buy"]
        sell_trades = [t for t in window if t["direction"] == "sell"]
        
        # Volume-weighted average price for buys and sells
        vwap_buy = (
            sum(t["price"] * t["volume"] for t in buy_trades) /
            sum(t["volume"] for t in buy_trades)
        ) if buy_trades else 0
        
        vwap_sell = (
            sum(t["price"] * t["volume"] for t in sell_trades) /
            sum(t["volume"] for t in sell_trades)
        ) if sell_trades else 0
        
        # Large trade ratio (> 2 std from mean)
        volumes = [t["volume"] for t in window]
        if len(volumes) > 1:
            mean_vol = np.mean(volumes)
            std_vol = np.std(volumes)
            threshold = mean_vol + 2 * std_vol
            
            large_buys = sum(
                1 for t in buy_trades if t["volume"] > threshold
            )
            large_sells = sum(
                1 for t in sell_trades if t["volume"] > threshold
            )
        else:
            large_buys = 0
            large_sells = 0
        
        return {
            "vwap_buy": float(vwap_buy),
            "vwap_sell": float(vwap_sell),
            "vwap_spread": float(vwap_buy - vwap_sell),
            "large_buys": large_buys,
            "large_sells": large_sells,
            "large_trade_ratio": float(
                (large_buys - large_sells) / (large_buys + large_sells + 1)
            ),
        }

    def detect_order_flow_divergence(self, price_change_pct: float) -> Dict[str, Any]:
        """
        Detect divergence between order flow and price.
        
        Positive divergence: price down but order flow bullish (potential reversal up)
        Negative divergence: price up but order flow bearish (potential reversal down)
        """
        signal = self.get_order_flow_signal()
        of_signal = signal["signal"]
        
        # Normalize price change
        price_signal = np.tanh(price_change_pct * 5)
        
        divergence = of_signal - price_signal
        
        if abs(divergence) < 0.3:
            div_type = "none"
        elif divergence > 0.3:
            div_type = "positive"  # Order flow bullish, price down
        else:
            div_type = "negative"  # Order flow bearish, price up
        
        return {
            "divergence": float(divergence),
            "type": div_type,
            "order_flow_signal": of_signal,
            "price_signal": float(price_signal),
            "strength": float(min(abs(divergence), 1.0)),
        }

    def get_trade_flow_metrics(self) -> Dict[str, Any]:
        """Get comprehensive trade flow statistics."""
        if not self._trades:
            return {}
        
        recent = self._trades[-self._imbalance_window:]
        
        buy_trades = [t for t in recent if t["direction"] == "buy"]
        sell_trades = [t for t in recent if t["direction"] == "sell"]
        
        return {
            "total_trades": len(recent),
            "buy_pct": len(buy_trades) / len(recent) * 100 if recent else 0,
            "sell_pct": len(sell_trades) / len(recent) * 100 if recent else 0,
            "avg_trade_size": float(np.mean([t["volume"] for t in recent])) if recent else 0,
            "median_trade_size": float(np.median([t["volume"] for t in recent])) if recent else 0,
            "std_trade_size": float(np.std([t["volume"] for t in recent])) if len(recent) > 1 else 0,
            "cumulative_delta": self._cumulative_delta,
        }

    def get_status(self) -> Dict[str, Any]:
        """Get analyzer status."""
        return {
            "classification_method": self._classification_method,
            "total_trades_processed": len(self._trades),
            "total_imbalance_observations": len(self._imbalances),
            "imbalance_window": self._imbalance_window,
            "cumulative_delta": self._cumulative_delta,
        }

    def reset(self):
        """Reset all state."""
        self._trades.clear()
        self._imbalances.clear()
        self._cumulative_delta = 0.0
        self._last_price = None

    def _trim_storage(self):
        """Trim storage to max_records."""
        while len(self._trades) > self._max_records:
            self._trades.pop(0)
        while len(self._imbalances) > self._max_records:
            self._imbalances.pop(0)
