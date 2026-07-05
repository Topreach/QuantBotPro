"""
S3: Liquidation Harvesting Strategy
====================================
Captures liquidation cascades by detecting extreme price moves
driven by forced liquidations. Enters after cascade exhaustion
to capture the rebound/recovery.
"""

import numpy as np
import pandas as pd
from typing import Any, Dict, Optional

from .base_strategy import BaseStrategy, Signal


class LiquidationStrategy(BaseStrategy):
    """
    Liquidation harvesting strategy.
    
    Detects:
    - Rapid price moves with high volume (liquidation cascades)
    - Funding rate spikes (long/short squeeze)
    - Open interest changes
    - Recovery/rebound after cascade exhaustion
    """
    
    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__("liquidation", params)
        self.liquidation_threshold = self.params.get("liquidation_threshold", 0.05)
        self.max_position_usd = self.params.get("max_position_usd", 5000)
    
    def generate_signal(self, market_data: pd.DataFrame, features: pd.DataFrame) -> Signal:
        if market_data.empty or features.empty:
            return Signal(self.name, 0, "", 0, 0.0)
        
        close = market_data['close'].values
        volume = market_data['volume'].values
        last_idx = -1
        
        # 1. Detect rapid price move
        price_change_5 = close[last_idx] / close[max(0, last_idx - 5)] - 1 if len(close) > 5 else 0
        price_change_10 = close[last_idx] / close[max(0, last_idx - 10)] - 1 if len(close) > 10 else 0
        
        # 2. Volume spike detection
        vol_ratio = features['volume_ratio_20'].iloc[last_idx] if 'volume_ratio_20' in features.columns else 1.0
        vol_change = features['volume_change_5'].iloc[last_idx] if 'volume_change_5' in features.columns else 0.0
        
        # 3. Volatility regime
        vol = features['volatility_20'].iloc[last_idx] if 'volatility_20' in features.columns else 0.0
        vol_ratio_short_long = features['vol_ratio_20'].iloc[last_idx] if 'vol_ratio_20' in features.columns else 1.0
        
        # 4. Detect liquidation cascade
        # Signature: rapid price move + volume spike + volatility expansion
        is_liquidation_event = (
            abs(price_change_5) > self.liquidation_threshold
            and vol_ratio > 2.0
            and vol_ratio_short_long > 1.5
        )
        
        # 5. Detect cascade exhaustion
        # After a sharp move, look for stabilization
        if len(close) > 15:
            recent_vol = np.std(close[-5:] / close[-6:-1] - 1) if len(close) > 6 else 1.0
            prior_vol = np.std(close[-15:-5] / close[-16:-6] - 1) if len(close) > 16 else 1.0
            volatility_contraction = recent_vol < prior_vol * 0.5
        else:
            volatility_contraction = False
        
        direction = 0.0
        confidence = 0.0
        
        if is_liquidation_event and volatility_contraction:
            # Cascade detected and exhausting - fade the move
            if price_change_5 < -self.liquidation_threshold:
                # Sharp drop with exhaustion - go long (rebound play)
                direction = 1.0
                confidence = min(1.0, abs(price_change_5) / 0.10)
            elif price_change_5 > self.liquidation_threshold:
                # Sharp rally with exhaustion - go short (pullback play)
                direction = -1.0
                confidence = min(1.0, abs(price_change_5) / 0.10)
        
        elif is_liquidation_event and not volatility_contraction:
            # Cascade still in progress - stay out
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
            expected_risk=liquidation_risk,
            metadata={
                'liquidation_count': liquidation_count,
                'net_liquidity': net_liquidity,
                'liquidations_1h': liquidations_1h,
            }
        )
    
    def get_requirements(self) -> Dict[str, Any]:
        return {
            'features': ['return_1', 'return_5', 'volume_ratio_20', 'volume_change_5',
                        'volatility_20', 'vol_ratio_20'],
            'timeframes': ['1m', '5m'],
            'min_history': 50,
        }
