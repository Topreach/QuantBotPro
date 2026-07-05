"""
Base Exchange Connector
=======================
Abstract interface for all exchange connectors.
Defines the contract for real-time and historical data ingestion.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple
import asyncio
import logging

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Tick:
    """Unified tick data structure across all exchanges."""
    symbol: str
    exchange: str
    timestamp: int  # milliseconds
    bid: float
    ask: float
    last_price: float
    volume: float
    bid_size: float
    ask_size: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'symbol': self.symbol,
            'exchange': self.exchange,
            'timestamp': self.timestamp,
            'bid': self.bid,
            'ask': self.ask,
            'last_price': self.last_price,
            'volume': self.volume,
            'bid_size': self.bid_size,
            'ask_size': self.ask_size,
        }
    
    @property
    def mid_price(self) -> float:
        return (self.bid + self.ask) / 2.0
    
    @property
    def spread(self) -> float:
        return self.ask - self.bid
    
    @property
    def spread_bps(self) -> float:
        return (self.spread / self.mid_price) * 10000


@dataclass
class OrderBookLevel:
    """Single level in order book."""
    price: float
    size: float
    order_count: Optional[int] = None


@dataclass
class OrderBook:
    """Full order book snapshot."""
    symbol: str
    exchange: str
    timestamp: int
    bids: List[OrderBookLevel]  # sorted by price descending
    asks: List[OrderBookLevel]  # sorted by price ascending
    
    @property
    def spread(self) -> float:
        if not self.bids or not self.asks:
            return float('inf')
        return self.asks[0].price - self.bids[0].price
    
    @property
    def mid_price(self) -> float:
        if not self.bids or not self.asks:
            return 0.0
        return (self.bids[0].price + self.asks[0].price) / 2.0


@dataclass
class OHLCV:
    """OHLCV candle data."""
    symbol: str
    exchange: str
    timestamp: int  # milliseconds, start of candle
    open: float
    high: float
    low: float
    close: float
    volume: float
    trades: Optional[int] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'symbol': self.symbol,
            'exchange': self.exchange,
            'timestamp': self.timestamp,
            'open': self.open,
            'high': self.high,
            'low': self.low,
            'close': self.close,
            'volume': self.volume,
            'trades': self.trades or 0,
        }


class DataCallback:
    """Callback interface for data events."""
    
    def __init__(self):
        self.on_tick: Optional[Callable[[Tick], None]] = None
        self.on_ohlcv: Optional[Callable[[OHLCV], None]] = None
        self.on_orderbook: Optional[Callable[[OrderBook], None]] = None
        self.on_error: Optional[Callable[[Exception], None]] = None


class BaseConnector(ABC):
    """
    Abstract base class for exchange connectors.
    
    All exchange-specific connectors must implement this interface.
    """
    
    def __init__(
        self,
        exchange_name: str,
        api_key: str = "",
        api_secret: str = "",
        testnet: bool = False,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.exchange_name = exchange_name
        self.api_key = api_key
        self.api_secret = api_secret
        self.testnet = testnet
        self.config = config or {}
        
        self.callbacks = DataCallback()
        self._running = False
        self._connected = False
        self._tasks: List[asyncio.Task] = []
        self._symbols: List[str] = []
    
    @abstractmethod
    async def connect(self) -> bool:
        """Establish connection to exchange."""
        pass
    
    @abstractmethod
    async def disconnect(self) -> bool:
        """Close connection to exchange."""
        pass
    
    @abstractmethod
    async def subscribe_ticker(self, symbol: str) -> bool:
        """Subscribe to real-time ticker updates."""
        pass
    
    @abstractmethod
    async def subscribe_orderbook(self, symbol: str, depth: int = 10) -> bool:
        """Subscribe to real-time order book updates."""
        pass
    
    @abstractmethod
    async def subscribe_ohlcv(self, symbol: str, timeframe: str = "1m") -> bool:
        """Subscribe to real-time OHLCV updates."""
        pass
    
    @abstractmethod
    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1m",
        since: Optional[int] = None,
        limit: int = 500,
    ) -> List[OHLCV]:
        """Fetch historical OHLCV data."""
        pass
    
    @abstractmethod
    async def fetch_orderbook(self, symbol: str, depth: int = 10) -> OrderBook:
        """Fetch current order book snapshot."""
        pass
    
    @abstractmethod
    async def fetch_ticker(self, symbol: str) -> Tick:
        """Fetch current ticker."""
        pass
    
    @abstractmethod
    async def get_balance(self) -> Dict[str, float]:
        """Get account balance."""
        pass
    
    @abstractmethod
    async def get_positions(self) -> List[Dict[str, Any]]:
        """Get current positions."""
        pass
    
    @abstractmethod
    async def place_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        quantity: float,
        price: Optional[float] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Place an order."""
        pass
    
    @abstractmethod
    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        """Cancel an order."""
        pass
    
    @abstractmethod
    async def get_order_status(self, order_id: str, symbol: str) -> Dict[str, Any]:
        """Get order status."""
        pass
    
    async def start(self, symbols: List[str]):
        """Start data streams for given symbols."""
        self._running = True
        self._symbols = symbols
        
        # Connect first
        connected = await self.connect()
        if not connected:
            raise ConnectionError(f"Failed to connect to {self.exchange_name}")
        
        # Subscribe to streams
        for symbol in symbols:
            await self.subscribe_ticker(symbol)
            await self.subscribe_orderbook(symbol)
            await self.subscribe_ohlcv(symbol)
        
        logger.info(f"{self.exchange_name} connector started for {symbols}")
    
    async def stop(self):
        """Stop all data streams."""
        self._running = False
        
        for task in self._tasks:
            task.cancel()
        
        await self.disconnect()
        logger.info(f"{self.exchange_name} connector stopped")
    
    @property
    def is_running(self) -> bool:
        return self._running
    
    def set_callbacks(self, callbacks: DataCallback):
        """Set data callbacks."""
        self.callbacks = callbacks
    
    def _normalize_symbol(self, symbol: str) -> str:
        """Normalize symbol to exchange format."""
        return symbol
    
    def _denormalize_symbol(self, symbol: str) -> str:
        """Convert exchange symbol back to standard format."""
        return symbol
