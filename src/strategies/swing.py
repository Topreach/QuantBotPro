"""
Swing Trading Strategy
======================
Medium-term trend-following strategy that captures larger price swings
over multiple days. Uses multiple timeframe analysis and trend strength
indicators to identify and ride sustained moves.

Features used:
- Multi-timeframe momentum (5, 10, 20 periods)
- Trend strength (ADX proxy via SMA slope)
- Volume trend confirmation
- Volatility-adjusted position sizing
- RSI for trend pullback entries
"""

import numpy as np
import pandas as pd
from typing import Any, Dict, Optional

from .base_strategy import BaseStrategy, Signal


class SwingStrategy(BaseStrategy):
    """
    Medium-term swing trading strategy.

    Captures multi-day price swings using:
    - Multi-period momentum for trend direction
    - SMA slope for trend strength
    - Volume trend for confirmation
    - Pullback entries using RSI

    Features used:
    - Returns (5, 10, 20 periods)
    - SMA values (10, 20, 50)
    - Volume ratio for trend confirmation
    - RSI for pullback detection
    - Volatility for position sizing
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__("swing", params)
        self.min_trend_strength = self.params.get("min_trend_strength", 0.005)
        self.max_position_usd = self.params.get("max_position_usd", 5000)
        self.pullback_rsi_low = self.params.get("pullback_rsi_low", 40)
        self.pullback_rsi_high = self.params.get("pullback_rsi_high", 60)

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

        # 1. Multi-period momentum
        mom_5 = features['return_5'].iloc[last_idx] if 'return_5' in features.columns else 0
        mom_10 = features['return_10'].iloc[last_idx] if 'return_10' in features.columns else 0
        mom_20 = features['return_20'].iloc[last_idx] if 'return_20' in features.columns else 0

        # 2. Trend strength via SMA slope
        sma_10 = features['sma_10'].iloc[last_idx] if 'sma_10' in features.columns else current_price
        sma_20 = features['sma_20'].iloc[last_idx] if 'sma_20' in features.columns else current_price
        sma_50 = features['sma_50'].iloc[last_idx] if 'sma_50' in features.columns else current_price

        # SMA slope: how fast is the moving average rising/falling
        sma_10_slope = (sma_10 / sma_20 - 1) if sma_20 > 0 else 0
        sma_20_slope = (sma_20 / sma_50 - 1) if sma_50 > 0 else 0

        # 3. Volume confirmation
        vol_ratio = features['volume_ratio_20'].iloc[last_idx] if 'volume_ratio_20' in features.columns else 1.0

        # 4. RSI for pullback detection
        rsi = features['rsi_14'].iloc[last_idx] if 'rsi_14' in features.columns else 50

        # 5. Volatility context
        volatility = features['volatility_20'].iloc[last_idx] if 'volatility_20' in features.columns else 0.02

        direction = 0.0
        confidence = 0.0

        # Determine trend direction from multi-period momentum
        # Bullish: all timeframes aligned up
        # Bearish: all timeframes aligned down
        bullish_momentum = mom_5 > 0 and mom_10 > 0 and mom_20 > 0
        bearish_momentum = mom_5 < 0 and mom_10 < 0 and mom_20 < 0
        mixed_momentum = not bullish_momentum and not bearish_momentum

        # Trend strength from SMA alignment
        bullish_trend = sma_10 > sma_20 > sma_50
        bearish_trend = sma_10 < sma_20 < sma_50

        # Volume trend confirmation
        volume_confirms = vol_ratio > 1.0

        if bullish_momentum and bullish_trend:
            # Strong uptrend
            if rsi < self.pullback_rsi_low:
                # Pullback in uptrend - buy opportunity
                direction = 1.0
                confidence = min(1.0, (self.pullback_rsi_low - rsi) / self.pullback_rsi_low * 0.9)
            elif rsi < 50:
                # Mild pullback
                direction = 1.0
                confidence = 0.6
            elif rsi < 70:
                # Trend continuation
                direction = 1.0
                confidence = 0.5
            else:
                # Overbought in uptrend - wait for pullback
                direction = 0.0
                confidence = 0.3
        elif bearish_momentum and bearish_trend:
            # Strong downtrend
            if rsi > self.pullback_rsi_high:
                # Pullback in downtrend - sell opportunity
                direction = -1.0
                confidence = min(1.0, (rsi - self.pullback_rsi_high) / (100 - self.pullback_rsi_high) * 0.9)
            elif rsi > 50:
                # Mild pullback
                direction = -1.0
                confidence = 0.6
            elif rsi > 30:
                # Trend continuation down
                direction = -1.0
                confidence = 0.5
            else:
                # Oversold in downtrend - wait for bounce
                direction = 0.0
                confidence = 0.3
        elif mixed_momentum and volume_confirms:
            # Mixed signals but volume confirms - trade the dominant shorter-term momentum
            if mom_5 > self.min_trend_strength and mom_10 > 0:
                direction = 1.0
                confidence = 0.4
            elif mom_5 < -self.min_trend_strength and mom_10 < 0:
                direction = -1.0
                confidence = 0.4
            else:
                # No clear trend
                direction = 0.0
                confidence = 0.2
        else:
            # No clear signal
            direction = 0.0
            confidence = 0.1

        # Adjust confidence by volume confirmation
        if not volume_confirms:
            confidence *= 0.8  # Low volume reduces confidence

        # Adjust confidence by volatility (lower vol = more confidence in trend)
        if volatility > 0.04:
            confidence *= 0.8  # High volatility reduces confidence

        timestamp = market_data.index[-1].timestamp() * 1000 if hasattr(market_data.index[-1], 'timestamp') else 0

        # Calculate expected return based on trend strength
        trend_strength = abs(sma_10_slope + sma_20_slope) / 2

        return Signal(
            strategy_name=self.name,
            timestamp=int(timestamp),
            symbol=self._extract_symbol(market_data),
            direction=direction,
            confidence=confidence,
            expected_return=trend_strength * 2 * direction,  # Expect trend to continue
            expected_risk=volatility * 1.5,
            metadata={
                'mom_5': float(mom_5),
                'mom_10': float(mom_10),
                'mom_20': float(mom_20),
                'sma_10_slope': float(sma_10_slope),
                'sma_20_slope': float(sma_20_slope),
                'rsi': float(rsi),
                'vol_ratio': float(vol_ratio),
                'trend_type': 'bullish' if bullish_trend else ('bearish' if bearish_trend else 'mixed'),
            }
        )

    def get_requirements(self) -> Dict[str, Any]:
        return {
            'features': ['return_5', 'return_10', 'return_20',
                        'sma_10', 'sma_20', 'sma_50',
                        'volume_ratio_20', 'rsi_14', 'volatility_20'],
            'timeframes': ['1h', '4h'],
            'min_history': 50,
        }
