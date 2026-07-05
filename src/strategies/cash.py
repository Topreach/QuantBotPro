"""
S5: Cash / Safe Haven Strategy
================================
The "do nothing" strategy that preserves capital during unfavorable conditions.
Acts as the default allocation when all other strategies have negative drift.
Critical for drawdown control and capital preservation.
"""

import numpy as np
import pandas as pd
from typing import Any, Dict, Optional

from .base_strategy import BaseStrategy, Signal


class CashStrategy(BaseStrategy):
    """
    Cash / safe haven strategy.
    
    This is the most important strategy in the system because:
    1. It preserves capital when no strategy has positive expected return
    2. It reduces drawdowns by defaulting to cash
    3. It provides dry powder for opportunities
    4. It's the strategy that prevents the system from over-trading
    
    The cash strategy always signals neutral (no position).
    It only generates non-neutral signals during extreme conditions
    (e.g., flight to safety, stablecoin yield opportunities).
    """
    
    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__("cash", params)
        self.min_cash_pct = self.params.get("min_cash_pct", 0.05)
    
    def generate_signal(self, market_data: pd.DataFrame, features: pd.DataFrame) -> Signal:
        """
        Cash strategy always returns neutral by default.
        
        Can be extended to:
        - Signal long during market crashes (flight to stablecoins)
        - Signal short during euphoria (prepare for crash)
        - Participate in yield farming / staking when safe
        """
        if market_data.empty:
            return Signal(self.name, 0, "", 0, 0.0)
        
        close = market_data['close'].values
        last_idx = -1
        
        # Check for extreme conditions
        volatility = features['volatility_20'].iloc[last_idx] if 'volatility_20' in features.columns else 0.0
        vol_percentile = 0.5
        
        if 'volatility_20' in features.columns:
            vol_history = features['volatility_20'].dropna().values
            if len(vol_history) > 20:
                vol_percentile = np.sum(vol_history <= volatility) / len(vol_history)
        
        # During extreme volatility, cash is the safest place
        # But we still return neutral - the strategy selector handles allocation
        direction = 0.0
        confidence = 1.0  # Always confident about being in cash
        
        timestamp = market_data.index[-1].timestamp() * 1000 if hasattr(market_data.index[-1], 'timestamp') else 0
        
        return Signal(
            strategy_name=self.name,
            timestamp=int(timestamp),
            symbol=self._extract_symbol(market_data),
            direction=direction,
            confidence=confidence,
            expected_return=0.0,  # No return from cash
            expected_risk=0.0,    # No risk from cash
            metadata={
                'vol_percentile': float(vol_percentile),
                'reason': 'capital_preservation',
                'min_cash_pct': self.min_cash_pct,
            }
        )
    
    def get_requirements(self) -> Dict[str, Any]:
        return {
            'features': [],
            'timeframes': [],
            'min_history': 0,
        }
    
    def get_performance(self) -> 'StrategyPerformance':
        """
        Cash strategy has zero return and zero risk.
        Its value is in reducing drawdowns of the overall portfolio.
        """
        from .base_strategy import StrategyPerformance
        return StrategyPerformance(
            sharpe_ratio=0.0,
            total_return=0.0,
            max_drawdown=0.0,
            n_trades=0,
        )
