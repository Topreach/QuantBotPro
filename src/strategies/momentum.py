"""
S1: Momentum Strategy (Trend Following)
========================================
Captures trending markets by going long in uptrends and short in downtrends.
Uses multiple timeframe momentum signals with Z-score entry/exit thresholds.
"""

import numpy as np
import pandas as pd
from typing import Any, Dict, Optional

from .base_strategy import BaseStrategy, Signal


class MomentumStrategy(BaseStrategy):
    """
    Trend-following momentum strategy.
    
    Features used:
    - Price returns over multiple horizons
    - Moving average crossovers
    - RSI for momentum confirmation
    - Volume confirmation
    """
    
    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__("momentum", params)
        self.lookback = self.params.get("lookback", 20)
        self.entry_zscore = self.params.get("entry_zscore", 1.5)
        self.exit_zscore = self.params.get("exit_zscore", 0.5)
    
    def generate_signal(self, market_data: pd.DataFrame, features: pd.DataFrame) -> Signal:
        if market_data.empty or features.empty:
            return Signal(
                strategy_name=self.name,
                timestamp=0,
                symbol=self._extract_symbol(market_data),
                direction=0,
                confidence=0.0,
            )
        
        close = market_data['close'].values
        last_idx = -1
        
        # 1. Multi-timeframe momentum
        mom_short = close[last_idx] / close[max(0, last_idx - 5)] - 1 if len(close) > 5 else 0
        mom_medium = close[last_idx] / close[max(0, last_idx - self.lookback)] - 1 if len(close) > self.lookback else 0
        mom_long = close[last_idx] / close[max(0, last_idx - 50)] - 1 if len(close) > 50 else 0
        
        # 2. Moving average crossover
        sma_short = np.mean(close[max(0, last_idx - 10):last_idx + 1]) if len(close) > 10 else close[last_idx]
        sma_long = np.mean(close[max(0, last_idx - self.lookback):last_idx + 1]) if len(close) > self.lookback else close[last_idx]
        ma_crossover = (sma_short - sma_long) / sma_long if sma_long > 0 else 0
        
        # 3. RSI confirmation
        rsi = features['rsi_14'].iloc[last_idx] if 'rsi_14' in features.columns else 50
        
        # 4. Volume confirmation
        vol_ratio = features['volume_ratio_20'].iloc[last_idx] if 'volume_ratio_20' in features.columns else 1.0
        
        # Composite momentum score
        momentum_score = (
            mom_short * 0.3 +
            mom_medium * 0.4 +
            mom_long * 0.1 +
            ma_crossover * 0.2
        )
        
        # Z-score normalization
        returns = features['return_1'].dropna().values if 'return_1' in features.columns else np.array([0])
        if len(returns) > 10:
            z = (momentum_score - np.mean(returns[-self.lookback:])) / (np.std(returns[-self.lookback:]) + 1e-10)
        else:
            z = momentum_score * 10  # Scale if insufficient history
        
        # Direction decision
        direction = 0.0
        confidence = 0.0
        
        if z > self.entry_zscore and rsi > 50 and vol_ratio > 0.8:
            # Strong uptrend
            direction = 1.0
            confidence = min(1.0, abs(z) / 3.0)
        elif z < -self.entry_zscore and rsi < 50 and vol_ratio > 0.8:
            # Strong downtrend
            direction = -1.0
            confidence = min(1.0, abs(z) / 3.0)
        elif abs(z) < self.exit_zscore:
            # Trend exhausted
            direction = 0.0
            confidence = 0.0
        else:
            # Maintain position with reduced confidence
            direction = np.sign(z) * 0.5
            confidence = min(0.5, abs(z) / 4.0)
        
        timestamp = market_data.index[-1].timestamp() * 1000 if hasattr(market_data.index[-1], 'timestamp') else 0
        
        return Signal(
            strategy_name=self.name,
            timestamp=int(timestamp),
            symbol=market_data.columns[0] if hasattr(market_data.columns, '__getitem__') else "",
            direction=direction,
            confidence=confidence,
            expected_return=momentum_score,
            expected_risk=1.0 / (vol_ratio + 0.1),
            metadata={
                'z_score': float(z),
                'rsi': float(rsi),
                'momentum_score': float(momentum_score),
                'vol_ratio': float(vol_ratio),
            }
        )
    
    def get_requirements(self) -> Dict[str, Any]:
        return {
            'features': ['return_1', 'return_5', 'return_10', 'return_20',
                        'rsi_14', 'volume_ratio_20'],
            'timeframes': ['5m', '1h'],
            'min_history': self.lookback + 10,
        }
