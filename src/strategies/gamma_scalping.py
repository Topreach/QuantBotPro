"""
S6: Gamma Scalping Strategy (Volatility Harvesting)
====================================================
Captures volatility by delta-hedging options positions.
Profits from realized volatility exceeding implied volatility.
Requires options data; falls back to volatility arbitrage when unavailable.
"""

import numpy as np
import pandas as pd
from typing import Any, Dict, Optional

from .base_strategy import BaseStrategy, Signal


class GammaScalpingStrategy(BaseStrategy):
    """
    Gamma scalping / volatility harvesting strategy.
    
    Core logic:
    - Buy options when implied volatility is low relative to history
    - Delta-hedge to capture realized vs implied volatility spread
    - Profit when realized volatility > implied volatility at purchase
    
    Fallback (when no options data):
    - Use volatility mean reversion
    - Trade VIX/volatility ETFs or futures
    """
    
    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__("gamma_scalping", params)
        self.min_iv_percentile = self.params.get("min_iv_percentile", 70)
        self.delta_target = self.params.get("delta_target", 0.0)
    
    def generate_signal(self, market_data: pd.DataFrame, features: pd.DataFrame) -> Signal:
        if market_data.empty or features.empty:
            return Signal(self.name, 0, "", 0, 0.0)
        
        close = market_data['close'].values
        last_idx = -1
        
        # 1. Volatility metrics
        current_vol = features['volatility_20'].iloc[last_idx] if 'volatility_20' in features.columns else 0.0
        vol_ratio = features['vol_ratio_20'].iloc[last_idx] if 'vol_ratio_20' in features.columns else 1.0
        
        # 2. Historical volatility percentile
        if 'volatility_20' in features.columns:
            vol_history = features['volatility_20'].dropna().values
            if len(vol_history) > 20:
                vol_percentile = np.sum(vol_history <= current_vol) / len(vol_history)
            else:
                vol_percentile = 0.5
        else:
            vol_percentile = 0.5
        
        # 3. Volatility of volatility (vol of vol)
        if 'volatility_20' in features.columns:
            vol_of_vol = float(features['volatility_20'].pct_change().std())
        else:
            vol_of_vol = 0.0
        
        # 4. Detect volatility regime
        # Low vol percentile -> vol expected to increase (buy vol)
        # High vol percentile -> vol expected to decrease (sell vol)
        
        direction = 0.0
        confidence = 0.0
        
        if vol_percentile < 0.3 and vol_ratio < 0.8:
            # Low volatility regime - expect vol expansion
            # Go long vol (buy options / long straddle)
            direction = 1.0  # Long volatility
            confidence = min(1.0, (0.3 - vol_percentile) * 3)
        elif vol_percentile > 0.7 and vol_ratio > 1.2:
            # High volatility regime - expect vol contraction
            # Go short vol (sell options / short straddle)
            direction = -1.0  # Short volatility
            confidence = min(1.0, (vol_percentile - 0.7) * 3)
        else:
            # Neutral volatility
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
            expected_risk=gamma_risk,
            metadata={
                'iv_percentile': iv_percentile,
                'gamma_exposure': gamma_exposure,
                'theta_decay': theta_decay,
            }
        )
    
    def get_requirements(self) -> Dict[str, Any]:
        return {
            'features': ['volatility_20', 'volatility_50', 'vol_ratio_20',
                        'atr_14', 'atr_percent'],
            'timeframes': ['15m', '1h'],
            'min_history': 100,
            'optional_data': ['options_chain', 'implied_volatility'],
        }
