"""
S7: Grid Trading Strategy
=========================
Range-bound market strategy that places buy/sell orders at predefined price levels.
Profits from price oscillations within a range by buying low and selling high.
Uses dynamic range adjustment based on volatility and ATR.
"""

import numpy as np
import pandas as pd
from typing import Any, Dict, Optional

from .base_strategy import BaseStrategy, Signal


class GridStrategy(BaseStrategy):
    """
    Grid trading strategy for range-bound markets.

    Detects when price is in a range and generates mean-reversion signals
    within that range. Uses ATR for dynamic grid spacing and Bollinger Bands
    for range detection.

    Features used:
    - ATR for grid spacing
    - Bollinger Bands for range boundaries
    - RSI for overbought/oversold within range
    - Volume confirmation
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__("grid", params)
        self.grid_levels = self.params.get("grid_levels", 5)
        self.atr_multiplier = self.params.get("atr_multiplier", 1.5)
        self.min_range_pct = self.params.get("min_range_pct", 0.02)
        self.max_position_usd = self.params.get("max_position_usd", 3000)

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
        current_price = close[last_idx]

        # 1. Detect if market is range-bound
        bb_position = features['bb_position_20'].iloc[last_idx] if 'bb_position_20' in features.columns else 0.5
        atr_percent = features['atr_percent'].iloc[last_idx] if 'atr_percent' in features.columns else 1.0
        volatility = features['volatility_20'].iloc[last_idx] if 'volatility_20' in features.columns else 0.02

        # 2. Check if price is within Bollinger Bands (range-bound)
        bb_width = abs(bb_position - 0.5) * 2  # 0 = at middle, 1 = at band
        is_ranging = bb_width < 0.8 and volatility < 0.03

        # 3. Calculate grid position
        # Map price position to grid level (0 = bottom, 1 = top)
        price_position = features['price_position_20'].iloc[last_idx] if 'price_position_20' in features.columns else 0.5

        # 4. RSI for confirmation
        rsi = features['rsi_14'].iloc[last_idx] if 'rsi_14' in features.columns else 50

        # 5. Volume check
        vol_ratio = features['volume_ratio_20'].iloc[last_idx] if 'volume_ratio_20' in features.columns else 1.0

        direction = 0.0
        confidence = 0.0

        if not is_ranging:
            # Market is trending - grid strategy stays neutral
            direction = 0.0
            confidence = 0.3
        elif price_position < 0.25 and rsi < 40:
            # Price near bottom of range - buy signal
            direction = 1.0
            confidence = min(1.0, (0.25 - price_position) / 0.25 * 0.8)
        elif price_position > 0.75 and rsi > 60:
            # Price near top of range - sell signal
            direction = -1.0
            confidence = min(1.0, (price_position - 0.75) / 0.25 * 0.8)
        elif price_position < 0.1:
            # Extreme bottom - strong buy
            direction = 1.0
            confidence = 0.9
        elif price_position > 0.9:
            # Extreme top - strong sell
            direction = -1.0
            confidence = 0.9
        else:
            # Middle of range - hold
            direction = 0.0
            confidence = 0.5

        # Adjust confidence by volume confirmation
        if vol_ratio < 0.5:
            confidence *= 0.7  # Low volume reduces confidence

        timestamp = market_data.index[-1].timestamp() * 1000 if hasattr(market_data.index[-1], 'timestamp') else 0

        return Signal(
            strategy_name=self.name,
            timestamp=int(timestamp),
            symbol=self._extract_symbol(market_data),
            direction=direction,
            confidence=confidence,
            expected_return=atr_percent * 0.01 * direction,  # Expect ATR-sized move
            expected_risk=atr_percent * 0.02,  # Risk is 2x ATR
            metadata={
                'bb_position': float(bb_position),
                'price_position': float(price_position),
                'is_ranging': bool(is_ranging),
                'rsi': float(rsi),
                'atr_percent': float(atr_percent),
                'grid_level': int(price_position * self.grid_levels),
            }
        )

    def get_requirements(self) -> Dict[str, Any]:
        return {
            'features': ['bb_position_20', 'price_position_20', 'rsi_14',
                        'volume_ratio_20', 'volatility_20', 'atr_percent'],
            'timeframes': ['1h'],
            'min_history': 20,
        }
