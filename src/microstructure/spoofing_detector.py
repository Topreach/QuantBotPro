"""
Spoofing Detector
=================
Detects market manipulation patterns including:
- Spoofing: Large orders placed and then canceled before execution
- Layering: Multiple orders at different price levels to create false depth
- Quote stuffing: Rapid order placement and cancellation
- Wash trading: Self-trades to create false volume
- Order book manipulation patterns
"""

from __future__ import annotations

import logging
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class ManipulationType(Enum):
    """Types of market manipulation."""
    SPOOFING = "spoofing"
    LAYERING = "layering"
    QUOTE_STUFFING = "quote_stuffing"
    WASH_TRADING = "wash_trading"
    PHISHING = "phishing"
    PUMP_AND_DUMP = "pump_and_dump"
    UNKNOWN = "unknown"


@dataclass
class SpoofingAlert:
    """Alert generated when manipulation is detected."""
    timestamp: datetime
    symbol: str
    manipulation_type: ManipulationType
    confidence: float  # 0.0 to 1.0
    description: str
    order_book_snapshot: Optional[Dict[str, Any]] = None
    detected_patterns: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "timestamp": self.timestamp.isoformat(),
            "symbol": self.symbol,
            "manipulation_type": self.manipulation_type.value,
            "confidence": self.confidence,
            "description": self.description,
            "detected_patterns": self.detected_patterns,
            "metadata": self.metadata,
        }


@dataclass
class OrderBookSnapshot:
    """Snapshot of the order book at a point in time."""
    timestamp: datetime
    symbol: str
    bids: List[Tuple[float, float]]  # (price, size)
    asks: List[Tuple[float, float]]  # (price, size)
    bid_volume: float
    ask_volume: float
    spread: float
    mid_price: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "symbol": self.symbol,
            "bid_volume": self.bid_volume,
            "ask_volume": self.ask_volume,
            "spread": self.spread,
            "mid_price": self.mid_price,
            "bid_levels": len(self.bids),
            "ask_levels": len(self.asks),
        }


class SpoofingDetector:
    """
    Real-time detection of market manipulation patterns.
    
    Detects:
    - Spoofing: Large limit orders placed then canceled
    - Layering: Multiple orders creating false depth
    - Quote stuffing: Rapid order book updates
    - Wash trading: Suspicious trade patterns
    - Order book imbalance anomalies
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._config = config or {}
        
        # Detection thresholds
        self._spoof_size_threshold = self._config.get(
            "spoof_size_threshold", 5.0
        )  # Multiplier of average order size
        self._spoof_cancel_time_ms = self._config.get(
            "spoof_cancel_time_ms", 500
        )  # Max time for suspicious cancellation
        self._layering_levels = self._config.get(
            "layering_levels", 3
        )  # Min levels for layering detection
        self._stuffing_rate = self._config.get(
            "stuffing_rate", 50
        )  # Max updates/sec before alert
        self._wash_trade_window_ms = self._config.get(
            "wash_trade_window_ms", 100
        )  # Window for wash trade detection
        
        # Detection state
        self._order_book_history: deque = deque(maxlen=1000)
        self._cancel_events: deque = deque(maxlen=5000)
        self._order_events: deque = deque(maxlen=5000)
        self._trade_events: deque = deque(maxlen=5000)
        
        # Per-symbol tracking
        self._symbol_books: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=100)
        )
        self._symbol_cancels: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=1000)
        )
        self._symbol_orders: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=1000)
        )
        
        # Alerts
        self._alerts: List[SpoofingAlert] = []
        self._max_alerts = self._config.get("max_alerts", 1000)
        
        # Running statistics
        self._avg_order_size: Dict[str, float] = {}
        self._update_timestamps: deque = deque(maxlen=100)
        
        # Suspicious order tracking
        self._active_large_orders: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    def process_order_book(
        self,
        symbol: str,
        bids: List[Tuple[float, float]],
        asks: List[Tuple[float, float]],
        timestamp: datetime,
    ) -> Optional[SpoofingAlert]:
        """
        Process an order book snapshot and detect manipulation.
        
        Args:
            symbol: Trading pair symbol
            bids: List of (price, size) tuples
            asks: List of (price, size) tuples
            timestamp: Snapshot timestamp
            
        Returns:
            SpoofingAlert if manipulation detected, None otherwise
        """
        # Create snapshot
        bid_volume = sum(size for _, size in bids[:10])
        ask_volume = sum(size for _, size in asks[:10])
        spread = asks[0][0] - bids[0][0] if bids and asks else 0.0
        mid_price = (asks[0][0] + bids[0][0]) / 2 if bids and asks else 0.0
        
        snapshot = OrderBookSnapshot(
            timestamp=timestamp,
            symbol=symbol,
            bids=bids,
            asks=asks,
            bid_volume=bid_volume,
            ask_volume=ask_volume,
            spread=spread,
            mid_price=mid_price,
        )
        
        self._order_book_history.append(snapshot)
        self._symbol_books[symbol].append(snapshot)
        
        # Run detection algorithms
        alert = None
        
        # Check for spoofing patterns
        alert = alert or self._detect_spoofing(symbol, snapshot)
        
        # Check for layering
        alert = alert or self._detect_layering(symbol, snapshot)
        
        # Check for quote stuffing
        alert = alert or self._detect_quote_stuffing(symbol, timestamp)
        
        # Check for order book imbalance anomalies
        alert = alert or self._detect_imbalance_anomaly(symbol, snapshot)
        
        if alert:
            self._alerts.append(alert)
            self._trim_alerts()
        
        return alert

    def process_cancel(
        self,
        symbol: str,
        order_id: str,
        price: float,
        size: float,
        timestamp: datetime,
        time_since_placement_ms: float,
    ) -> Optional[SpoofingAlert]:
        """
        Process an order cancellation event.
        
        Args:
            symbol: Trading pair symbol
            order_id: Order identifier
            price: Order price
            size: Order size
            timestamp: Cancellation timestamp
            time_since_placement_ms: Time since order was placed (ms)
            
        Returns:
            SpoofingAlert if suspicious cancellation detected
        """
        cancel_event = {
            "symbol": symbol,
            "order_id": order_id,
            "price": price,
            "size": size,
            "timestamp": timestamp,
            "time_since_placement_ms": time_since_placement_ms,
        }
        self._cancel_events.append(cancel_event)
        self._symbol_cancels[symbol].append(cancel_event)
        
        # Check for spoofing: large order canceled quickly
        avg_size = self._avg_order_size.get(symbol, size)
        size_ratio = size / avg_size if avg_size > 0 else 1.0
        
        if (size_ratio > self._spoof_size_threshold and
                time_since_placement_ms < self._spoof_cancel_time_ms):
            
            # Check if this is a recurring pattern
            recent_cancels = [
                c for c in self._symbol_cancels[symbol]
                if (c["time_since_placement_ms"] < self._spoof_cancel_time_ms and
                    c["size"] / self._avg_order_size.get(symbol, 1.0) > self._spoof_size_threshold)
            ]
            
            confidence = min(0.5 + len(recent_cancels) * 0.1, 0.95)
            
            alert = SpoofingAlert(
                timestamp=timestamp,
                symbol=symbol,
                manipulation_type=ManipulationType.SPOOFING,
                confidence=confidence,
                description=(
                    f"Large order {size:.2f} ({size_ratio:.1f}x avg) canceled "
                    f"in {time_since_placement_ms:.0f}ms"
                ),
                detected_patterns=["rapid_cancel", "large_order_cancel"],
                metadata={
                    "order_id": order_id,
                    "price": price,
                    "size": size,
                    "size_ratio": size_ratio,
                    "time_ms": time_since_placement_ms,
                    "recent_patterns": len(recent_cancels),
                },
            )
            
            self._alerts.append(alert)
            self._trim_alerts()
            return alert
        
        return None

    def process_trade(
        self,
        symbol: str,
        price: float,
        size: float,
        buyer_id: Optional[str],
        seller_id: Optional[str],
        timestamp: datetime,
    ) -> Optional[SpoofingAlert]:
        """
        Process a trade event and detect wash trading.
        
        Args:
            symbol: Trading pair symbol
            price: Trade price
            size: Trade size
            buyer_id: Buyer identifier (if available)
            seller_id: Seller identifier (if available)
            timestamp: Trade timestamp
            
        Returns:
            SpoofingAlert if wash trading detected
        """
        trade_event = {
            "symbol": symbol,
            "price": price,
            "size": size,
            "buyer_id": buyer_id,
            "seller_id": seller_id,
            "timestamp": timestamp,
        }
        self._trade_events.append(trade_event)
        
        # Update average order size
        if symbol not in self._avg_order_size:
            self._avg_order_size[symbol] = size
        else:
            self._avg_order_size[symbol] = (
                0.95 * self._avg_order_size[symbol] + 0.05 * size
            )
        
        # Detect wash trading if we have buyer/seller info
        if buyer_id and seller_id and buyer_id == seller_id:
            alert = SpoofingAlert(
                timestamp=timestamp,
                symbol=symbol,
                manipulation_type=ManipulationType.WASH_TRADING,
                confidence=0.9,
                description=f"Self-trade detected: buyer={buyer_id}, seller={seller_id}",
                detected_patterns=["self_trade"],
                metadata={
                    "price": price,
                    "size": size,
                    "buyer_id": buyer_id,
                    "seller_id": seller_id,
                },
            )
            self._alerts.append(alert)
            self._trim_alerts()
            return alert
        
        # Detect rapid buy-sell cycles (potential wash trading)
        if buyer_id and seller_id:
            alert = self._detect_wash_trading_cycle(symbol, buyer_id, seller_id, timestamp)
            if alert:
                self._alerts.append(alert)
                self._trim_alerts()
                return alert
        
        return None

    def _detect_spoofing(
        self, symbol: str, snapshot: OrderBookSnapshot
    ) -> Optional[SpoofingAlert]:
        """
        Detect spoofing by analyzing order book dynamics.
        
        Spoofing pattern: Large orders appear and disappear quickly,
        creating false impression of supply/demand.
        """
        if len(self._symbol_books[symbol]) < 5:
            return None
        
        recent = list(self._symbol_books[symbol])[-5:]
        
        # Check for large orders that appear and disappear
        suspicious_bid_changes = 0
        suspicious_ask_changes = 0
        
        for i in range(1, len(recent)):
            prev = recent[i - 1]
            curr = recent[i]
            
            # Check bid side
            if prev.bids and curr.bids:
                prev_top_bid = prev.bids[0]
                curr_top_bid = curr.bids[0]
                
                # Large bid appeared
                if (curr_top_bid[1] > prev_top_bid[1] * self._spoof_size_threshold and
                        curr_top_bid[0] > prev_top_bid[0]):
                    suspicious_bid_changes += 1
                
                # Large bid disappeared
                if (prev_top_bid[1] > curr_top_bid[1] * self._spoof_size_threshold and
                        prev_top_bid[0] < curr_top_bid[0]):
                    suspicious_bid_changes += 1
            
            # Check ask side
            if prev.asks and curr.asks:
                prev_top_ask = prev.asks[0]
                curr_top_ask = curr.asks[0]
                
                # Large ask appeared
                if (curr_top_ask[1] > prev_top_ask[1] * self._spoof_size_threshold and
                        curr_top_ask[0] < prev_top_ask[0]):
                    suspicious_ask_changes += 1
                
                # Large ask disappeared
                if (prev_top_ask[1] > curr_top_ask[1] * self._spoof_size_threshold and
                        prev_top_ask[0] > curr_top_ask[0]):
                    suspicious_ask_changes += 1
        
        total_suspicious = suspicious_bid_changes + suspicious_ask_changes
        
        if total_suspicious >= 3:
            confidence = min(0.5 + total_suspicious * 0.1, 0.9)
            return SpoofingAlert(
                timestamp=snapshot.timestamp,
                symbol=symbol,
                manipulation_type=ManipulationType.SPOOFING,
                confidence=confidence,
                description=(
                    f"Spoofing pattern detected: {suspicious_bid_changes} bid "
                    f"and {suspicious_ask_changes} ask anomalies"
                ),
                detected_patterns=["order_book_oscillation"],
                metadata={
                    "suspicious_bid_changes": suspicious_bid_changes,
                    "suspicious_ask_changes": suspicious_ask_changes,
                    "total_suspicious": total_suspicious,
                },
            )
        
        return None

    def _detect_layering(
        self, symbol: str, snapshot: OrderBookSnapshot
    ) -> Optional[SpoofingAlert]:
        """
        Detect layering: multiple orders at different price levels
        placed simultaneously to create false depth.
        """
        if not snapshot.bids or not snapshot.asks:
            return None
        
        # Check for unnatural order size patterns across levels
        bid_sizes = [size for _, size in snapshot.bids[:self._layering_levels + 2]]
        ask_sizes = [size for _, size in snapshot.asks[:self._layering_levels + 2]]
        
        # Layering pattern: similar large sizes across multiple levels
        if len(bid_sizes) >= self._layering_levels:
            bid_mean = np.mean(bid_sizes[:self._layering_levels])
            bid_std = np.std(bid_sizes[:self._layering_levels])
            
            # Check if multiple levels have similar large sizes
            if bid_std > 0 and bid_mean > 0:
                bid_cv = bid_std / bid_mean  # Coefficient of variation
                
                # Low CV + large sizes = potential layering
                if bid_cv < 0.3 and bid_mean > self._avg_order_size.get(symbol, 1.0) * 3:
                    return SpoofingAlert(
                        timestamp=snapshot.timestamp,
                        symbol=symbol,
                        manipulation_type=ManipulationType.LAYERING,
                        confidence=0.7,
                        description=(
                            f"Bid layering detected: {self._layering_levels}+ levels "
                            f"with uniform large sizes (CV={bid_cv:.2f})"
                        ),
                        detected_patterns=["uniform_depth", "layered_orders"],
                        metadata={
                            "side": "bid",
                            "levels": self._layering_levels,
                            "mean_size": float(bid_mean),
                            "cv": float(bid_cv),
                        },
                    )
        
        if len(ask_sizes) >= self._layering_levels:
            ask_mean = np.mean(ask_sizes[:self._layering_levels])
            ask_std = np.std(ask_sizes[:self._layering_levels])
            
            if ask_std > 0 and ask_mean > 0:
                ask_cv = ask_std / ask_mean
                
                if ask_cv < 0.3 and ask_mean > self._avg_order_size.get(symbol, 1.0) * 3:
                    return SpoofingAlert(
                        timestamp=snapshot.timestamp,
                        symbol=symbol,
                        manipulation_type=ManipulationType.LAYERING,
                        confidence=0.7,
                        description=(
                            f"Ask layering detected: {self._layering_levels}+ levels "
                            f"with uniform large sizes (CV={ask_cv:.2f})"
                        ),
                        detected_patterns=["uniform_depth", "layered_orders"],
                        metadata={
                            "side": "ask",
                            "levels": self._layering_levels,
                            "mean_size": float(ask_mean),
                            "cv": float(ask_cv),
                        },
                    )
        
        return None

    def _detect_quote_stuffing(
        self, symbol: str, timestamp: datetime
    ) -> Optional[SpoofingAlert]:
        """
        Detect quote stuffing: rapid order placement and cancellation
        to overload market data feeds.
        """
        self._update_timestamps.append(timestamp)
        
        if len(self._update_timestamps) < 10:
            return None
        
        # Calculate update rate
        time_window = (self._update_timestamps[-1] - self._update_timestamps[0]).total_seconds()
        if time_window <= 0:
            return None
        
        update_rate = len(self._update_timestamps) / time_window
        
        if update_rate > self._stuffing_rate:
            confidence = min(0.5 + (update_rate - self._stuffing_rate) / self._stuffing_rate * 0.4, 0.95)
            
            return SpoofingAlert(
                timestamp=timestamp,
                symbol=symbol,
                manipulation_type=ManipulationType.QUOTE_STUFFING,
                confidence=confidence,
                description=(
                    f"Quote stuffing detected: {update_rate:.0f} updates/sec "
                    f"(threshold: {self._stuffing_rate})"
                ),
                detected_patterns=["high_update_rate", "quote_stuffing"],
                metadata={
                    "update_rate": float(update_rate),
                    "threshold": self._stuffing_rate,
                    "time_window": float(time_window),
                },
            )
        
        return None

    def _detect_wash_trading_cycle(
        self,
        symbol: str,
        buyer_id: str,
        seller_id: str,
        timestamp: datetime,
    ) -> Optional[SpoofingAlert]:
        """
        Detect wash trading by finding rapid buy-sell cycles
        between the same parties.
        """
        # Look for recent trades involving these parties
        recent_trades = list(self._trade_events)[-20:]
        
        # Check if buyer and seller have traded with each other recently
        same_pair_trades = [
            t for t in recent_trades
            if (t["buyer_id"] == buyer_id and t["seller_id"] == seller_id) or
               (t["buyer_id"] == seller_id and t["seller_id"] == buyer_id)
        ]
        
        if len(same_pair_trades) >= 3:
            # Check time between trades
            times = [t["timestamp"] for t in same_pair_trades[-3:]]
            if len(times) >= 2:
                avg_gap = (times[-1] - times[0]).total_seconds() / (len(times) - 1)
                
                if avg_gap < 1.0:  # Less than 1 second between trades
                    return SpoofingAlert(
                        timestamp=timestamp,
                        symbol=symbol,
                        manipulation_type=ManipulationType.WASH_TRADING,
                        confidence=0.8,
                        description=(
                            f"Wash trading cycle detected: {len(same_pair_trades)} trades "
                            f"between {buyer_id[:8]} and {seller_id[:8]} in {avg_gap:.1f}s"
                        ),
                        detected_patterns=["rapid_cycle", "same_pair_trading"],
                        metadata={
                            "buyer_id": buyer_id,
                            "seller_id": seller_id,
                            "trade_count": len(same_pair_trades),
                            "avg_gap_seconds": float(avg_gap),
                        },
                    )
        
        return None

    def _detect_imbalance_anomaly(
        self, symbol: str, snapshot: OrderBookSnapshot
    ) -> Optional[SpoofingAlert]:
        """
        Detect anomalous order book imbalances that may indicate manipulation.
        """
        if len(self._symbol_books[symbol]) < 20:
            return None
        
        recent = list(self._symbol_books[symbol])[-20:]
        
        # Calculate historical imbalance stats
        imbalances = []
        for snap in recent:
            total_vol = snap.bid_volume + snap.ask_volume
            if total_vol > 0:
                imbalance = (snap.bid_volume - snap.ask_volume) / total_vol
                imbalances.append(imbalance)
        
        if not imbalances:
            return None
        
        current_imbalance = imbalances[-1]
        mean_imbalance = np.mean(imbalances[:-1])
        std_imbalance = np.std(imbalances[:-1])
        
        if std_imbalance > 0:
            z_score = abs(current_imbalance - mean_imbalance) / std_imbalance
            
            if z_score > 3.0:  # 3 sigma event
                return SpoofingAlert(
                    timestamp=snapshot.timestamp,
                    symbol=symbol,
                    manipulation_type=ManipulationType.SPOOFING,
                    confidence=min(0.5 + (z_score - 3.0) * 0.15, 0.9),
                    description=(
                        f"Order book imbalance anomaly: z-score={z_score:.1f}, "
                        f"imbalance={current_imbalance:.2f}"
                    ),
                    detected_patterns=["imbalance_anomaly"],
                    metadata={
                        "z_score": float(z_score),
                        "current_imbalance": float(current_imbalance),
                        "mean_imbalance": float(mean_imbalance),
                        "std_imbalance": float(std_imbalance),
                    },
                )
        
        return None

    def get_recent_alerts(
        self, limit: int = 50, manipulation_type: Optional[ManipulationType] = None
    ) -> List[Dict[str, Any]]:
        """Get recent manipulation alerts."""
        if manipulation_type:
            filtered = [
                a for a in self._alerts
                if a.manipulation_type == manipulation_type
            ]
        else:
            filtered = self._alerts
        
        return [a.to_dict() for a in filtered[-limit:]]

    def get_alert_summary(self) -> Dict[str, Any]:
        """Get summary of detected manipulation."""
        summary: Dict[str, Any] = {
            "total_alerts": len(self._alerts),
            "by_type": defaultdict(int),
            "avg_confidence": 0.0,
            "recent_alerts": [],
        }
        
        if not self._alerts:
            return dict(summary)
        
        for alert in self._alerts:
            summary["by_type"][alert.manipulation_type.value] += 1
        
        summary["avg_confidence"] = float(
            np.mean([a.confidence for a in self._alerts])
        )
        summary["by_type"] = dict(summary["by_type"])
        
        # Recent alerts (last 10)
        summary["recent_alerts"] = [
            a.to_dict() for a in self._alerts[-10:]
        ]
        
        return summary

    def get_status(self) -> Dict[str, Any]:
        """Get detector status."""
        return {
            "total_alerts": len(self._alerts),
            "tracked_symbols": list(self._symbol_books.keys()),
            "spoof_threshold": self._spoof_size_threshold,
            "cancel_time_ms": self._spoof_cancel_time_ms,
            "stuffing_rate_threshold": self._stuffing_rate,
            "order_book_snapshots": len(self._order_book_history),
            "cancel_events": len(self._cancel_events),
            "trade_events": len(self._trade_events),
        }

    def reset(self):
        """Reset all state."""
        self._order_book_history.clear()
        self._cancel_events.clear()
        self._order_events.clear()
        self._trade_events.clear()
        self._symbol_books.clear()
        self._symbol_cancels.clear()
        self._symbol_orders.clear()
        self._alerts.clear()
        self._avg_order_size.clear()
        self._update_timestamps.clear()
        self._active_large_orders.clear()

    def _trim_alerts(self):
        """Trim alerts to max_alerts."""
        while len(self._alerts) > self._max_alerts:
            self._alerts.pop(0)
