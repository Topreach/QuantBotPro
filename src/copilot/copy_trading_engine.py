"""
Copy Trading Engine
===================
Phase 3: Commercial Platform — allows users to automatically copy trades
from top-performing traders (signal providers).

Key Concepts:
- SignalProvider: A trader whose positions are copied
- CopyRelation: Links a follower to a signal provider
- CopyTrade: A single copied trade with scaling
"""

import logging
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class CopyMode(Enum):
    """How copy trades are scaled relative to the signal provider."""
    FIXED_LOT = "fixed_lot"          # Fixed position size per trade
    PROPORTIONAL = "proportional"     # Proportional to follower's balance
    RATIO = "ratio"                   # Fixed ratio of provider's position


class RiskLevel(Enum):
    """Risk level for copy trading."""
    CONSERVATIVE = "conservative"     # 0.25x scaling
    MODERATE = "moderate"             # 0.5x scaling
    AGGRESSIVE = "aggressive"         # 1.0x scaling


@dataclass
class SignalProvider:
    """A trader whose signals/positions can be copied."""
    id: str
    name: str
    total_followers: int = 0
    total_pnl: float = 0.0
    win_rate: float = 0.0
    total_trades: int = 0
    sharpe_ratio: float = 0.0
    max_drawdown: float = 0.0
    roi_30d: float = 0.0
    roi_90d: float = 0.0
    avg_trade_duration_hours: float = 0.0
    preferred_markets: List[str] = field(default_factory=list)
    is_active: bool = True
    risk_score: float = 0.5  # 0 (low) to 1 (high)
    created_at: str = ""
    updated_at: str = ""


@dataclass
class CopyRelation:
    """Links a follower to a signal provider with copy parameters."""
    id: str
    follower_id: str
    provider_id: str
    copy_mode: CopyMode = CopyMode.PROPORTIONAL
    risk_level: RiskLevel = RiskLevel.MODERATE
    max_allocation: float = 1000.0  # Max USD to allocate
    min_trade_size: float = 10.0
    max_trades_per_day: int = 20
    is_active: bool = True
    total_copied_pnl: float = 0.0
    total_copied_trades: int = 0
    created_at: str = ""
    updated_at: str = ""


@dataclass
class CopyTrade:
    """A single trade that was copied from a provider."""
    id: str
    relation_id: str
    provider_id: str
    follower_id: str
    symbol: str
    side: str  # buy/sell
    provider_quantity: float
    copied_quantity: float
    entry_price: float
    current_price: Optional[float] = None
    exit_price: Optional[float] = None
    pnl: Optional[float] = None
    pnl_percent: Optional[float] = None
    status: str = "open"  # open / closed
    opened_at: str = ""
    closed_at: Optional[str] = None


class CopyTradingEngine:
    """
    Manages copy trading relationships and executes copied trades.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self._providers: Dict[str, SignalProvider] = {}
        self._relations: Dict[str, CopyRelation] = {}
        self._trades: Dict[str, CopyTrade] = {}
        self._seed_data()

    def _seed_data(self):
        """Seed with sample signal providers."""
        now = datetime.utcnow().isoformat() + "Z"
        providers = [
            SignalProvider(
                id="sp-001", name="CryptoWhale Alpha",
                total_followers=3420, total_pnl=284500.0,
                win_rate=0.72, total_trades=1560, sharpe_ratio=1.9,
                max_drawdown=0.18, roi_30d=8.4, roi_90d=24.1,
                avg_trade_duration_hours=36.5,
                preferred_markets=["BTC/USDT", "ETH/USDT", "SOL/USDT"],
                risk_score=0.45, created_at=now, updated_at=now,
            ),
            SignalProvider(
                id="sp-002", name="DeFi Yield Seeker",
                total_followers=2180, total_pnl=156800.0,
                win_rate=0.81, total_trades=890, sharpe_ratio=2.3,
                max_drawdown=0.12, roi_30d=5.2, roi_90d=18.7,
                avg_trade_duration_hours=72.0,
                preferred_markets=["ETH/USDT", "AAVE/USDT", "UNI/USDT"],
                risk_score=0.30, created_at=now, updated_at=now,
            ),
            SignalProvider(
                id="sp-003", name="Momentum Runner",
                total_followers=1560, total_pnl=412000.0,
                win_rate=0.65, total_trades=2340, sharpe_ratio=1.4,
                max_drawdown=0.28, roi_30d=15.2, roi_90d=42.0,
                avg_trade_duration_hours=12.0,
                preferred_markets=["BTC/USDT", "DOGE/USDT", "PEPE/USDT"],
                risk_score=0.75, created_at=now, updated_at=now,
            ),
            SignalProvider(
                id="sp-004", name="Arbitrage Bot Pro",
                total_followers=890, total_pnl=98500.0,
                win_rate=0.88, total_trades=4560, sharpe_ratio=3.1,
                max_drawdown=0.05, roi_30d=3.8, roi_90d=11.2,
                avg_trade_duration_hours=0.5,
                preferred_markets=["BTC/USDT", "ETH/USDT"],
                risk_score=0.15, created_at=now, updated_at=now,
            ),
            SignalProvider(
                id="sp-005", name="Swing Trader Pro",
                total_followers=4100, total_pnl=520000.0,
                win_rate=0.69, total_trades=780, sharpe_ratio=1.7,
                max_drawdown=0.22, roi_30d=10.1, roi_90d=31.5,
                avg_trade_duration_hours=96.0,
                preferred_markets=["BTC/USDT", "ETH/USDT", "LINK/USDT", "MATIC/USDT"],
                risk_score=0.55, created_at=now, updated_at=now,
            ),
        ]
        for p in providers:
            self._providers[p.id] = p

    def get_providers(self, sort_by: str = "followers") -> List[SignalProvider]:
        """Get all signal providers, optionally sorted."""
        providers = list(self._providers.values())
        if sort_by == "followers":
            providers.sort(key=lambda p: p.total_followers, reverse=True)
        elif sort_by == "roi":
            providers.sort(key=lambda p: p.roi_30d, reverse=True)
        elif sort_by == "win_rate":
            providers.sort(key=lambda p: p.win_rate, reverse=True)
        elif sort_by == "risk":
            providers.sort(key=lambda p: p.risk_score)
        return providers

    def get_provider(self, provider_id: str) -> Optional[SignalProvider]:
        """Get a specific signal provider."""
        return self._providers.get(provider_id)

    def start_copying(
        self,
        follower_id: str,
        provider_id: str,
        copy_mode: str = "proportional",
        risk_level: str = "moderate",
        max_allocation: float = 1000.0,
    ) -> Optional[CopyRelation]:
        """Start copying a signal provider."""
        if provider_id not in self._providers:
            logger.warning(f"Provider {provider_id} not found")
            return None

        # Check if already copying
        for rel in self._relations.values():
            if (rel.follower_id == follower_id and
                rel.provider_id == provider_id and
                rel.is_active):
                logger.warning(f"Already copying provider {provider_id}")
                return None

        relation_id = f"cr-{datetime.utcnow().strftime('%Y%m%d%H%M%S')}-{random.randint(100, 999)}"
        now = datetime.utcnow().isoformat() + "Z"

        relation = CopyRelation(
            id=relation_id,
            follower_id=follower_id,
            provider_id=provider_id,
            copy_mode=CopyMode(copy_mode),
            risk_level=RiskLevel(risk_level),
            max_allocation=max_allocation,
            is_active=True,
            created_at=now,
            updated_at=now,
        )

        self._relations[relation_id] = relation
        self._providers[provider_id].total_followers += 1
        logger.info(f"Follower {follower_id} started copying {provider_id}")
        return relation

    def stop_copying(self, relation_id: str) -> bool:
        """Stop copying a signal provider."""
        if relation_id not in self._relations:
            return False
        self._relations[relation_id].is_active = False
        self._relations[relation_id].updated_at = datetime.utcnow().isoformat() + "Z"
        return True

    def get_follower_relations(self, follower_id: str) -> List[CopyRelation]:
        """Get all active copy relations for a follower."""
        return [
            r for r in self._relations.values()
            if r.follower_id == follower_id
        ]

    def get_provider_followers(self, provider_id: str) -> List[CopyRelation]:
        """Get all followers of a specific provider."""
        return [
            r for r in self._relations.values()
            if r.provider_id == provider_id and r.is_active
        ]

    def record_provider_trade(
        self,
        provider_id: str,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
    ) -> List[CopyTrade]:
        """Record a trade by a signal provider and execute copies for all followers."""
        if provider_id not in self._providers:
            return []

        copied_trades = []
        now = datetime.utcnow().isoformat() + "Z"

        for rel in self._relations.values():
            if (rel.provider_id == provider_id and
                rel.is_active and
                rel.follower_id != provider_id):

                # Calculate copied quantity based on mode
                copied_qty = self._calculate_copy_quantity(rel, quantity, price)
                if copied_qty <= 0:
                    continue

                trade_id = f"ct-{datetime.utcnow().strftime('%Y%m%d%H%M%S')}-{random.randint(1000, 9999)}"
                trade = CopyTrade(
                    id=trade_id,
                    relation_id=rel.id,
                    provider_id=provider_id,
                    follower_id=rel.follower_id,
                    symbol=symbol,
                    side=side,
                    provider_quantity=quantity,
                    copied_quantity=copied_qty,
                    entry_price=price,
                    status="open",
                    opened_at=now,
                )
                self._trades[trade_id] = trade
                copied_trades.append(trade)
                rel.total_copied_trades += 1

        self._providers[provider_id].total_trades += 1
        return copied_trades

    def _calculate_copy_quantity(
        self,
        relation: CopyRelation,
        provider_quantity: float,
        price: float,
    ) -> float:
        """Calculate the quantity to copy based on the relation parameters."""
        risk_multipliers = {
            RiskLevel.CONSERVATIVE: 0.25,
            RiskLevel.MODERATE: 0.5,
            RiskLevel.AGGRESSIVE: 1.0,
        }
        risk_mult = risk_multipliers.get(relation.risk_level, 0.5)

        if relation.copy_mode == CopyMode.FIXED_LOT:
            # Fixed size per trade
            base_qty = relation.max_allocation / price * 0.1
        elif relation.copy_mode == CopyMode.RATIO:
            # Fixed ratio of provider's position
            base_qty = provider_quantity * 0.1
        else:
            # Proportional to allocation
            base_qty = relation.max_allocation / price * risk_mult

        qty = base_qty * risk_mult
        max_qty = relation.max_allocation / price
        return min(max(qty, relation.min_trade_size / price), max_qty)

    def get_follower_trades(
        self,
        follower_id: str,
        status: Optional[str] = None,
        limit: int = 50,
    ) -> List[CopyTrade]:
        """Get all copy trades for a follower."""
        trades = [
            t for t in self._trades.values()
            if t.follower_id == follower_id
        ]
        if status:
            trades = [t for t in trades if t.status == status]
        trades.sort(key=lambda t: t.opened_at, reverse=True)
        return trades[:limit]

    def get_status(self) -> Dict[str, Any]:
        """Get engine status summary."""
        active_providers = sum(1 for p in self._providers.values() if p.is_active)
        active_relations = sum(1 for r in self._relations.values() if r.is_active)
        open_trades = sum(1 for t in self._trades.values() if t.status == "open")

        return {
            "total_providers": len(self._providers),
            "active_providers": active_providers,
            "total_relations": len(self._relations),
            "active_relations": active_relations,
            "total_trades": len(self._trades),
            "open_trades": open_trades,
        }
