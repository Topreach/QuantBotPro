"""
Liquidity Analyzer
==================
Analyzes market liquidity across multiple dimensions:
- Market depth (order book liquidity at various price levels)
- Bid-ask spread analysis (quoted, effective, realized)
- Liquidity scoring (composite liquidity metrics)
- Resilience analysis (how quickly liquidity recovers after trades)
- Adverse selection detection
- Transaction cost estimation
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


class LiquidityTier(Enum):
    """Liquidity classification tiers."""
    DEEP = "deep"          # Highly liquid, tight spreads
    MODERATE = "moderate"  # Adequate liquidity
    THIN = "thin"          # Low liquidity, wide spreads
    ILLIQUID = "illiquid"  # Very low liquidity


@dataclass
class MarketDepth:
    """Market depth at a point in time."""
    timestamp: datetime
    symbol: str
    bid_depth: Dict[float, float]  # price -> size
    ask_depth: Dict[float, float]  # price -> size
    total_bid_volume: float
    total_ask_volume: float
    bid_ask_ratio: float  # bid_volume / ask_volume
    depth_imbalance: float  # (bid - ask) / (bid + ask)
    
    # Depth at various levels
    depth_bid_1pct: float  # Volume within 1% of mid price (bid side)
    depth_ask_1pct: float  # Volume within 1% of mid price (ask side)
    depth_bid_2pct: float
    depth_ask_2pct: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "symbol": self.symbol,
            "total_bid_volume": self.total_bid_volume,
            "total_ask_volume": self.total_ask_volume,
            "bid_ask_ratio": self.bid_ask_ratio,
            "depth_imbalance": self.depth_imbalance,
            "depth_bid_1pct": self.depth_bid_1pct,
            "depth_ask_1pct": self.depth_ask_1pct,
            "depth_bid_2pct": self.depth_bid_2pct,
            "depth_ask_2pct": self.depth_ask_2pct,
            "bid_levels": len(self.bid_depth),
            "ask_levels": len(self.ask_depth),
        }


@dataclass
class LiquidityScore:
    """Composite liquidity score."""
    timestamp: datetime
    symbol: str
    overall_score: float  # 0.0 (illiquid) to 1.0 (deep)
    tier: LiquidityTier
    
    # Component scores
    spread_score: float
    depth_score: float
    resilience_score: float
    volume_score: float
    slippage_score: float
    
    # Raw metrics
    quoted_spread_bps: float
    effective_spread_bps: float
    depth_1pct_usd: float
    resilience_time_sec: float
    avg_trade_size_usd: float
    estimated_slippage_bps: float
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "symbol": self.symbol,
            "overall_score": self.overall_score,
            "tier": self.tier.value,
            "spread_score": self.spread_score,
            "depth_score": self.depth_score,
            "resilience_score": self.resilience_score,
            "volume_score": self.volume_score,
            "slippage_score": self.slippage_score,
            "quoted_spread_bps": self.quoted_spread_bps,
            "effective_spread_bps": self.effective_spread_bps,
            "depth_1pct_usd": self.depth_1pct_usd,
            "resilience_time_sec": self.resilience_time_sec,
            "avg_trade_size_usd": self.avg_trade_size_usd,
            "estimated_slippage_bps": self.estimated_slippage_bps,
        }


class LiquidityAnalyzer:
    """
    Comprehensive market liquidity analyzer.
    
    Features:
    - Real-time market depth analysis
    - Bid-ask spread decomposition (quoted, effective, realized)
    - Composite liquidity scoring
    - Liquidity resilience measurement
    - Transaction cost estimation
    - Adverse selection detection
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._config = config or {}
        
        # Analysis parameters
        self._depth_levels = self._config.get("depth_levels", 10)
        self._resilience_window = self._config.get("resilience_window", 60)  # seconds
        self._score_decay = self._config.get("score_decay", 0.95)
        self._max_records = self._config.get("max_records", 10000)
        
        # Internal state
        self._depth_history: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=self._max_records)
        )
        self._trade_history: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=self._max_records)
        )
        self._spread_history: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=self._max_records)
        )
        self._scores: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=1000)
        )
        
        # Running statistics
        self._liquidity_tiers: Dict[str, LiquidityTier] = {}
        self._avg_spread: Dict[str, float] = {}
        self._avg_depth: Dict[str, float] = {}
        
        # Resilience tracking
        self._trade_impact: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=100)
        )

    def analyze_depth(
        self,
        symbol: str,
        bids: List[Tuple[float, float]],
        asks: List[Tuple[float, float]],
        timestamp: datetime,
    ) -> MarketDepth:
        """
        Analyze order book depth.
        
        Args:
            symbol: Trading pair symbol
            bids: List of (price, size) tuples
            asks: List of (price, size) tuples
            timestamp: Snapshot timestamp
            
        Returns:
            MarketDepth analysis
        """
        if not bids or not asks:
            raise ValueError("Bids and asks cannot be empty")
        
        mid_price = (asks[0][0] + bids[0][0]) / 2
        
        # Total volume
        total_bid_volume = sum(size for _, size in bids[:self._depth_levels])
        total_ask_volume = sum(size for _, size in asks[:self._depth_levels])
        
        # Depth imbalance
        total_depth = total_bid_volume + total_ask_volume
        depth_imbalance = (
            (total_bid_volume - total_ask_volume) / total_depth
            if total_depth > 0 else 0.0
        )
        
        # Depth at 1% and 2% from mid
        depth_bid_1pct = sum(
            size for price, size in bids
            if price >= mid_price * 0.99
        )
        depth_ask_1pct = sum(
            size for price, size in asks
            if price <= mid_price * 1.01
        )
        depth_bid_2pct = sum(
            size for price, size in bids
            if price >= mid_price * 0.98
        )
        depth_ask_2pct = sum(
            size for price, size in asks
            if price <= mid_price * 1.02
        )
        
        depth = MarketDepth(
            timestamp=timestamp,
            symbol=symbol,
            bid_depth={price: size for price, size in bids[:self._depth_levels]},
            ask_depth={price: size for price, size in asks[:self._depth_levels]},
            total_bid_volume=total_bid_volume,
            total_ask_volume=total_ask_volume,
            bid_ask_ratio=total_bid_volume / total_ask_volume if total_ask_volume > 0 else float('inf'),
            depth_imbalance=depth_imbalance,
            depth_bid_1pct=depth_bid_1pct,
            depth_ask_1pct=depth_ask_1pct,
            depth_bid_2pct=depth_bid_2pct,
            depth_ask_2pct=depth_ask_2pct,
        )
        
        self._depth_history[symbol].append(depth)
        return depth

    def analyze_spread(
        self,
        symbol: str,
        best_bid: float,
        best_ask: float,
        timestamp: datetime,
        trade_price: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Analyze bid-ask spread.
        
        Args:
            symbol: Trading pair symbol
            best_bid: Best bid price
            best_ask: Best ask price
            timestamp: Analysis timestamp
            trade_price: Optional trade price for effective spread
            
        Returns:
            Spread analysis dictionary
        """
        mid_price = (best_bid + best_ask) / 2
        quoted_spread = best_ask - best_bid
        quoted_spread_bps = (quoted_spread / mid_price) * 10000 if mid_price > 0 else 0
        
        result = {
            "timestamp": timestamp.isoformat(),
            "symbol": symbol,
            "best_bid": best_bid,
            "best_ask": best_ask,
            "mid_price": mid_price,
            "quoted_spread": quoted_spread,
            "quoted_spread_bps": quoted_spread_bps,
            "effective_spread_bps": None,
            "realized_spread_bps": None,
            "adverse_selection_bps": None,
        }
        
        # Effective spread (if trade occurred)
        if trade_price is not None:
            effective_spread = 2 * abs(trade_price - mid_price)
            effective_spread_bps = (effective_spread / mid_price) * 10000 if mid_price > 0 else 0
            result["effective_spread_bps"] = effective_spread_bps
            
            # Realized spread (requires future mid price - estimated here)
            # For now, use a proxy based on recent spread history
            recent_spreads = list(self._spread_history[symbol])[-20:]
            if recent_spreads:
                avg_realized_ratio = 0.7  # Typically 70% of effective
                realized_spread_bps = effective_spread_bps * avg_realized_ratio
                result["realized_spread_bps"] = realized_spread_bps
                result["adverse_selection_bps"] = effective_spread_bps - realized_spread_bps
        
        # Update running average
        if symbol not in self._avg_spread:
            self._avg_spread[symbol] = quoted_spread_bps
        else:
            self._avg_spread[symbol] = (
                0.9 * self._avg_spread[symbol] + 0.1 * quoted_spread_bps
            )
        
        self._spread_history[symbol].append(result)
        
        return result

    def estimate_slippage(
        self,
        symbol: str,
        order_size: float,
        side: str,  # "buy" or "sell"
        bids: List[Tuple[float, float]],
        asks: List[Tuple[float, float]],
    ) -> Dict[str, Any]:
        """
        Estimate slippage for a given order size.
        
        Args:
            symbol: Trading pair symbol
            order_size: Order size in base currency
            side: "buy" or "sell"
            bids: Current bid levels (price, size)
            asks: Current ask levels (price, size)
            
        Returns:
            Slippage estimation dictionary
        """
        if not bids or not asks:
            return {"slippage_bps": 0, "fill_price": 0, "levels_consumed": 0}
        
        mid_price = (asks[0][0] + bids[0][0]) / 2
        remaining = order_size
        total_cost = 0.0
        levels_consumed = 0
        
        if side == "buy":
            levels = asks
            for price, size in levels:
                fill = min(remaining, size)
                total_cost += fill * price
                remaining -= fill
                levels_consumed += 1
                if remaining <= 0:
                    break
        else:
            levels = bids
            for price, size in levels:
                fill = min(remaining, size)
                total_cost += fill * price
                remaining -= fill
                levels_consumed += 1
                if remaining <= 0:
                    break
        
        if order_size - remaining > 0:
            filled = order_size - remaining
            avg_fill_price = total_cost / filled if filled > 0 else mid_price
            slippage_bps = abs(avg_fill_price - mid_price) / mid_price * 10000 if mid_price > 0 else 0
        else:
            avg_fill_price = mid_price
            slippage_bps = 0.0
        
        return {
            "slippage_bps": float(slippage_bps),
            "avg_fill_price": float(avg_fill_price),
            "levels_consumed": levels_consumed,
            "filled_pct": float((order_size - remaining) / order_size * 100) if order_size > 0 else 0,
            "unfilled_size": float(remaining),
        }

    def measure_resilience(
        self,
        symbol: str,
        trade_price: float,
        trade_size: float,
        timestamp: datetime,
    ) -> Dict[str, Any]:
        """
        Measure liquidity resilience after a trade.
        
        Resilience = how quickly the spread and depth recover
        after a trade execution.
        """
        # Record trade impact
        impact = {
            "timestamp": timestamp,
            "trade_price": trade_price,
            "trade_size": trade_size,
        }
        self._trade_impact[symbol].append(impact)
        
        # Get recent depth snapshots
        recent_depth = list(self._depth_history[symbol])
        if len(recent_depth) < 2:
            return {
                "resilience_time_sec": None,
                "spread_widening_bps": 0,
                "depth_recovery": 0,
                "resilience_score": 0.5,
            }
        
        # Compare spread before and after trade
        pre_trade = recent_depth[-2]
        post_trade = recent_depth[-1]
        
        if not pre_trade.bid_depth or not pre_trade.ask_depth:
            return {
                "resilience_time_sec": None,
                "spread_widening_bps": 0,
                "depth_recovery": 0,
                "resilience_score": 0.5,
            }
        
        # Estimate mid prices
        pre_mid = (list(pre_trade.ask_depth.keys())[0] + list(pre_trade.bid_depth.keys())[0]) / 2
        post_mid = (list(post_trade.ask_depth.keys())[0] + list(post_trade.bid_depth.keys())[0]) / 2
        
        pre_spread = list(pre_trade.ask_depth.keys())[0] - list(pre_trade.bid_depth.keys())[0]
        post_spread = list(post_trade.ask_depth.keys())[0] - list(post_trade.bid_depth.keys())[0]
        
        spread_widening_bps = (
            (post_spread - pre_spread) / pre_mid * 10000
            if pre_mid > 0 else 0
        )
        
        # Depth recovery (how much depth returned)
        pre_depth = pre_trade.total_bid_volume + pre_trade.total_ask_volume
        post_depth = post_trade.total_bid_volume + post_trade.total_ask_volume
        
        depth_recovery = min(post_depth / pre_depth, 1.0) if pre_depth > 0 else 1.0
        
        # Resilience score: higher = more resilient
        spread_penalty = min(abs(spread_widening_bps) / 10, 1.0)
        resilience_score = max(0.0, depth_recovery * (1 - spread_penalty))
        
        return {
            "resilience_time_sec": None,  # Would need continuous monitoring
            "spread_widening_bps": float(spread_widening_bps),
            "depth_recovery": float(depth_recovery),
            "resilience_score": float(resilience_score),
        }

    def compute_liquidity_score(
        self,
        symbol: str,
        bids: List[Tuple[float, float]],
        asks: List[Tuple[float, float]],
        timestamp: datetime,
        recent_trades: Optional[List[Dict[str, Any]]] = None,
    ) -> LiquidityScore:
        """
        Compute composite liquidity score.
        
        Score components (each 0.0 to 1.0):
        - Spread score: tight spreads = high score
        - Depth score: deep order book = high score
        - Resilience score: quick recovery = high score
        - Volume score: high trading volume = high score
        - Slippage score: low slippage = high score
        """
        if not bids or not asks:
            raise ValueError("Bids and asks cannot be empty")
        
        mid_price = (asks[0][0] + bids[0][0]) / 2
        quoted_spread = asks[0][0] - bids[0][0]
        quoted_spread_bps = (quoted_spread / mid_price) * 10000 if mid_price > 0 else 0
        
        # 1. Spread score (0-1)
        # Spread < 1bp = 1.0, Spread > 100bps = 0.0
        spread_score = max(0.0, 1.0 - np.log10(1 + quoted_spread_bps) / 3)
        
        # 2. Depth score (0-1)
        depth_1pct = sum(
            size for price, size in bids + asks
            if abs(price - mid_price) / mid_price <= 0.01
        )
        depth_1pct_usd = depth_1pct * mid_price
        
        # Depth > $10M = 1.0, Depth < $1K = 0.0
        depth_score = min(1.0, np.log10(1 + depth_1pct_usd) / 7)
        
        # 3. Resilience score
        resilience_metrics = self.measure_resilience(symbol, mid_price, 0, timestamp)
        resilience_score = resilience_metrics["resilience_score"]
        
        # 4. Volume score (from recent trades)
        volume_score = 0.5  # Default neutral
        if recent_trades:
            volumes = [t.get("size", 0) * t.get("price", mid_price) for t in recent_trades]
            if volumes:
                avg_volume_usd = np.mean(volumes)
                # Volume > $1M/min = 1.0, Volume < $1K = 0.0
                volume_score = min(1.0, np.log10(1 + avg_volume_usd) / 6)
        
        # 5. Slippage score
        # Estimate slippage for a $10K order
        slippage_est = self.estimate_slippage(symbol, 10000 / mid_price, "buy", bids, asks)
        slippage_bps = slippage_est["slippage_bps"]
        # Slippage < 1bp = 1.0, Slippage > 100bps = 0.0
        slippage_score = max(0.0, 1.0 - np.log10(1 + slippage_bps) / 3)
        
        # Composite score (weighted average)
        weights = {
            "spread": 0.30,
            "depth": 0.25,
            "resilience": 0.15,
            "volume": 0.15,
            "slippage": 0.15,
        }
        
        overall_score = (
            weights["spread"] * spread_score +
            weights["depth"] * depth_score +
            weights["resilience"] * resilience_score +
            weights["volume"] * volume_score +
            weights["slippage"] * slippage_score
        )
        
        # Determine tier
        if overall_score >= 0.8:
            tier = LiquidityTier.DEEP
        elif overall_score >= 0.5:
            tier = LiquidityTier.MODERATE
        elif overall_score >= 0.2:
            tier = LiquidityTier.THIN
        else:
            tier = LiquidityTier.ILLIQUID
        
        score = LiquidityScore(
            timestamp=timestamp,
            symbol=symbol,
            overall_score=overall_score,
            tier=tier,
            spread_score=spread_score,
            depth_score=depth_score,
            resilience_score=resilience_score,
            volume_score=volume_score,
            slippage_score=slippage_score,
            quoted_spread_bps=quoted_spread_bps,
            effective_spread_bps=quoted_spread_bps * 0.8,  # Estimate
            depth_1pct_usd=depth_1pct_usd,
            resilience_time_sec=resilience_metrics.get("resilience_time_sec") or 0.0,
            avg_trade_size_usd=float(np.mean([t.get("size", 0) * t.get("price", mid_price) for t in recent_trades])) if recent_trades else 0,
            estimated_slippage_bps=slippage_bps,
        )
        
        self._scores[symbol].append(score)
        self._liquidity_tiers[symbol] = tier
        
        return score

    def get_liquidity_signal(self, symbol: str) -> Dict[str, Any]:
        """
        Generate a trading signal based on liquidity conditions.
        
        Returns:
            Dict with signal, strength, and recommendations
        """
        recent_scores = list(self._scores.get(symbol, []))
        if not recent_scores:
            return {"signal": 0.0, "strength": 0.0, "tier": "unknown"}
        
        latest = recent_scores[-1]
        
        # Signal: positive = good liquidity, negative = poor liquidity
        signal = (latest.overall_score - 0.5) * 2  # Map [0,1] to [-1,1]
        
        # Strength: how confident we are
        strength = abs(signal) * latest.overall_score
        
        # Recommendations
        recommendations = []
        if latest.tier == LiquidityTier.ILLIQUID:
            recommendations.append("avoid_trading")
        elif latest.tier == LiquidityTier.THIN:
            recommendations.append("reduce_position_size")
            recommendations.append("use_limit_orders")
        elif latest.tier == LiquidityTier.MODERATE:
            recommendations.append("normal_trading")
        else:
            recommendations.append("aggressive_trading")
        
        if latest.estimated_slippage_bps > 50:
            recommendations.append("high_slippage_warning")
        
        return {
            "signal": float(signal),
            "strength": float(strength),
            "tier": latest.tier.value,
            "overall_score": latest.overall_score,
            "estimated_slippage_bps": latest.estimated_slippage_bps,
            "recommendations": recommendations,
        }

    def get_liquidity_summary(self, symbol: str) -> Dict[str, Any]:
        """Get comprehensive liquidity summary for a symbol."""
        recent_scores = list(self._scores.get(symbol, []))
        recent_depth = list(self._depth_history.get(symbol, []))
        
        if not recent_scores:
            return {"symbol": symbol, "status": "no_data"}
        
        latest_score = recent_scores[-1]
        
        # Score trend
        if len(recent_scores) >= 10:
            recent_values = [s.overall_score for s in recent_scores[-10:]]
            score_trend = recent_values[-1] - recent_values[0]
        else:
            score_trend = 0.0
        
        # Spread trend
        recent_spreads = list(self._spread_history.get(symbol, []))
        spread_trend = 0.0
        if len(recent_spreads) >= 10:
            spread_values = [s["quoted_spread_bps"] for s in recent_spreads[-10:]]
            spread_trend = spread_values[-1] - spread_values[0]
        
        return {
            "symbol": symbol,
            "tier": latest_score.tier.value,
            "overall_score": latest_score.overall_score,
            "score_trend": float(score_trend),
            "spread_bps": latest_score.quoted_spread_bps,
            "spread_trend": float(spread_trend),
            "depth_1pct_usd": latest_score.depth_1pct_usd,
            "estimated_slippage_bps": latest_score.estimated_slippage_bps,
            "components": {
                "spread": latest_score.spread_score,
                "depth": latest_score.depth_score,
                "resilience": latest_score.resilience_score,
                "volume": latest_score.volume_score,
                "slippage": latest_score.slippage_score,
            },
            "recommendations": self.get_liquidity_signal(symbol)["recommendations"],
            "n_observations": len(recent_scores),
        }

    def get_status(self) -> Dict[str, Any]:
        """Get analyzer status."""
        return {
            "tracked_symbols": list(self._scores.keys()),
            "liquidity_tiers": {
                sym: tier.value for sym, tier in self._liquidity_tiers.items()
            },
            "depth_snapshots": sum(len(d) for d in self._depth_history.values()),
            "spread_observations": sum(len(s) for s in self._spread_history.values()),
            "score_observations": sum(len(s) for s in self._scores.values()),
            "avg_spread_bps": {
                sym: float(spread) for sym, spread in self._avg_spread.items()
            },
        }

    def reset(self):
        """Reset all state."""
        self._depth_history.clear()
        self._trade_history.clear()
        self._spread_history.clear()
        self._scores.clear()
        self._liquidity_tiers.clear()
        self._avg_spread.clear()
        self._avg_depth.clear()
        self._trade_impact.clear()
