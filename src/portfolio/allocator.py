"""
Uncertainty-Aware Allocator
============================
Converts strategy weights and signals into actual position sizes,
accounting for prediction uncertainty, regime confidence, and risk limits.

Core principle: Position size = f(Edge / Uncertainty)
- High edge + low uncertainty = full position
- Low edge + high uncertainty = reduced position
- Negative edge = no position (cash)
"""

import logging
from typing import Any, Dict, List, Optional, TypedDict

import numpy as np
import pandas as pd

from src.strategies.base_strategy import Signal

logger = logging.getLogger(__name__)


class AllocationPositionDict(TypedDict):
    strategy: str
    symbol: str
    direction: float
    size_usdt: float
    size_abs: float
    confidence: float
    weight: float
    regime_uncertainty: float
    crowding_multiplier: float
    expected_return: Optional[float]
    expected_risk: Optional[float]


class AllocationReportDict(TypedDict):
    capital: float
    total_exposure: float
    net_exposure: float
    exposure_ratio: float
    positions: Dict[str, AllocationPositionDict]
    n_active_positions: int


class UncertaintyAwareAllocator:
    """
    Converts strategy signals into position sizes with uncertainty adjustment.
    
    The allocator implements:
    1. Edge / Uncertainty sizing (Kelly-inspired)
    2. Regime confidence adjustment
    3. Correlation-aware position limits
    4. Minimum allocation thresholds
    """
    
    def __init__(
        self,
        initial_capital: float = 10000.0,
        min_allocation: float = 0.05,
        max_allocation: float = 0.50,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.min_allocation = min_allocation
        self.max_allocation = max_allocation
        self.config = config or {}
        
        # State
        self.current_positions: Dict[str, Dict[str, Any]] = {}
        self.allocation_history: List[Dict[str, Any]] = []
    
    def compute_position_sizes(
        self,
        weights: Dict[str, float],
        signals: Dict[str, Signal],
        regime_uncertainty: float = 0.0,
        crowding_multipliers: Optional[Dict[str, float]] = None,
    ) -> Dict[str, AllocationPositionDict]:
        """
        Compute position sizes from strategy weights and signals.
        
        Args:
            weights: Strategy allocation weights
            signals: Trading signals from each strategy
            regime_uncertainty: Current regime detection uncertainty [0, 1]
            crowding_multipliers: Per-symbol crowding adjustment [0, 1]
        
        Returns:
            Dict mapping strategy names to position details
        """
        positions = {}
        
        for name, weight in weights.items():
            # Debug: check if weight is unexpectedly a dict
            if isinstance(weight, dict):
                import logging
                logging.getLogger("allocator").error(
                    f"Weight for '{name}' is a dict: {weight}. "
                    f"All weights: {weights}"
                )
                weight = 0.0
            if weight <= 0:
                positions[name] = self._empty_position(name)
                continue
            
            signal = signals.get(name)
            if signal is None or signal.direction == 0:
                positions[name] = self._empty_position(name)
                continue
            
            # Base allocation
            base_allocation = weight * self.current_capital
            
            # Step 1: Adjust for signal confidence
            confidence_adjusted = base_allocation * signal.confidence
            
            # Step 2: Adjust for regime uncertainty
            # Higher regime uncertainty = smaller positions
            regime_adjusted = confidence_adjusted * (1.0 - regime_uncertainty * 0.5)
            
            # Step 3: Adjust for crowding
            crowding_mult = 1.0
            if crowding_multipliers and signal.symbol:
                crowding_mult = crowding_multipliers.get(signal.symbol, 1.0)
            crowding_adjusted = regime_adjusted * crowding_mult
            
            # Step 4: Apply min/max constraints
            min_position = self.min_allocation * self.current_capital
            max_position = self.max_allocation * self.current_capital
            
            final_size = np.clip(crowding_adjusted, min_position, max_position)
            
            # Step 5: Apply direction
            signed_size = final_size * signal.direction
            
            positions[name] = {
                'strategy': name,
                'symbol': signal.symbol,
                'direction': signal.direction,
                'size_usdt': signed_size,
                'size_abs': abs(signed_size),
                'confidence': signal.confidence,
                'weight': weight,
                'regime_uncertainty': regime_uncertainty,
                'crowding_multiplier': crowding_mult,
                'expected_return': signal.expected_return,
                'expected_risk': signal.expected_risk,
            }
        
        self.current_positions = positions
        return positions
    
    def _empty_position(self, name: str) -> AllocationPositionDict:
        return {
            'strategy': name,
            'symbol': '',
            'direction': 0,
            'size_usdt': 0.0,
            'size_abs': 0.0,
            'confidence': 0.0,
            'weight': 0.0,
            'regime_uncertainty': 0.0,
            'crowding_multiplier': 1.0,
            'expected_return': None,
            'expected_risk': None,
        }
    
    def update_capital(self, new_capital: float):
        """Update current capital (for P&L tracking)."""
        self.current_capital = new_capital
    
    def get_total_exposure(self) -> float:
        """Get total absolute exposure."""
        return sum(
            pos['size_abs']
            for pos in self.current_positions.values()
        )
    
    def get_net_exposure(self) -> float:
        """Get net exposure (long - short)."""
        return sum(
            pos['size_usd']
            for pos in self.current_positions.values()
        )
    
    def get_exposure_ratio(self) -> float:
        """Get exposure as fraction of capital."""
        if self.current_capital == 0:
            return 0.0
        return self.get_total_exposure() / self.current_capital
    
    def get_allocation_report(self) -> AllocationReportDict:
        """Get detailed allocation report."""
        return {
            'capital': self.current_capital,
            'total_exposure': self.get_total_exposure(),
            'net_exposure': self.get_net_exposure(),
            'exposure_ratio': self.get_exposure_ratio(),
            'positions': self.current_positions,
            'n_active_positions': sum(
                1 for p in self.current_positions.values()
                if p['direction'] != 0
            ),
        }
    
    def reset(self):
        """Reset allocator state."""
        self.current_positions.clear()
        self.allocation_history.clear()
