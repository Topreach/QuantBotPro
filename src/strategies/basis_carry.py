"""
S4: Basis / Carry Strategy (Funding Arbitrage)
================================================
Captures funding rate arbitrage in perpetual futures markets.
Goes long when funding is negative (shorts pay longs) and
short when funding is positive (longs pay shorts).
"""

import numpy as np
import pandas as pd
from typing import Any, Dict, Optional

from .base_strategy import BaseStrategy, Signal


class BasisCarryStrategy(BaseStrategy):
    """
    Funding rate arbitrage strategy.
    
    Captures the basis/carry by:
    - Monitoring funding rates across exchanges
    - Entering positions when funding is extreme
    - Exiting when funding normalizes
    - Managing leverage based on funding magnitude
    """
    
    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__("basis_carry", params)
        self.min_funding_rate = self.params.get("min_funding_rate", 0.0001)
        self.max_leverage = self.params.get("max_leverage", 3.0)
    
    def generate_signal(self, market_data: pd.DataFrame, features: pd.DataFrame) -> Signal:
        if market_data.empty or features.empty:
            return Signal(self.name, 0, "", 0, 0.0)
        
        # Note: Funding rate data comes from exchange-specific data
        # This strategy requires funding rate as an input feature
        funding_rate = features['funding_rate'].iloc[-1] if 'funding_rate' in features.columns else 0
        
        # If no funding rate data, use basis (futures - spot) as proxy
        if 'basis' in features.columns:
            basis = features['basis'].iloc[-1]
        else:
            basis = 0.0
        
        # Use whatever carry signal is available
        carry_signal = funding_rate if funding_rate != 0 else basis
        
        direction = 0.0
        confidence = 0.0
        
        if carry_signal < -self.min_funding_rate:
            # Negative funding: shorts paying longs -> go long
            direction = 1.0
            confidence = min(1.0, abs(carry_signal) / (self.min_funding_rate * 5))
        elif carry_signal > self.min_funding_rate:
            # Positive funding: longs paying shorts -> go short
            direction = -1.0
            confidence = min(1.0, abs(carry_signal) / (self.min_funding_rate * 5))
        else:
            # Funding near zero - no carry trade
            direction = 0.0
            confidence = 0.0
        
        timestamp = market_data.index[-1].timestamp() * 1000 if hasattr(market_data.index[-1], 'timestamp') else 0
        
        return Signal(
            strategy_name=self.name,
            timestamp=timestamp,
            symbol=self._extract_symbol(market_data),
            direction=direction,
            confidence=confidence,
            expected_return=expected_return,
            expected_risk=carry_risk,
            metadata={
                'funding_rate': funding_rate,
                'basis_pct': basis_pct,
                'annualized_carry': annualized_carry,
            }
        )
    
    def get_requirements(self) -> Dict[str, Any]:
        return {
            'features': ['funding_rate', 'basis'],
            'timeframes': ['1h', '4h', '8h'],  # Funding settles every 8h on most exchanges
            'min_history': 10,
            'exchange_data': ['funding_rate', 'mark_price', 'index_price'],
        }
