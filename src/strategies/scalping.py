"""
S9: Scalping Strategy
=====================
Short-term momentum scalping strategy that captures small price movements
using order book imbalance, short-term momentum, and volatility breakouts.
Designed for high-frequency signals with tight stop-losses.
"""

import numpy as np
import pandas as pd
from typing import Any, Dict, Optional

from .base_strategy import BaseStrategy, Signal


class ScalpingStrategy(BaseStrategy):
    """
    Short-term scalping strategy.

    Captures small price movements using:
    - Short-term momentum (1-3 period returns)
    - Volume spikes for confirmation
    - Volatility breakouts
    - RSI divergences at extremes

    Features used:
    - Short-term returns (1, 3 periods)
    - Volume ratio for confirmation
    - RSI for overbought/oversold
    - ATR for stop-loss placement
    - Volatility for breakout detection
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__("scalping", params)
        self.min_momentum = self.params.get("min_momentum", 0.002)
        self.max_position_usd = self.params.get("max_position_usd", 2000)
        self.stop_loss_atr = self.params.get("stop_loss_atr", 1.5)
        self.take_profit_atr = self.params.get("take_profit_atr", 3.0)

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

        # 1. Short-term momentum
        mom_1 = close[last_idx] / close[max(0, last_idx - 1)] - 1 if len(close) > 1 else 0
        mom_3 = close[last_idx] / close[max(0, last_idx - 3)] - 1 if len(close) > 3 else 0

        # 2. Volume confirmation
        vol_ratio = features['volume_ratio_20'].iloc[last_idx] if 'volume_ratio_20' in features.columns else 1.0
        volume_change = features['volume_change_5'].iloc[last_idx] if 'volume_change_5' in features.columns else 0.0

        # 3. RSI for extreme detection
        rsi = features['rsi_14'].iloc[last_idx] if 'rsi_14' in features.columns else 50

        # 4. ATR for volatility context
        atr_percent = features['atr_percent'].iloc[last_idx] if 'atr_percent' in features.columns else 0.5

        # 5. Volatility regime
        volatility = features['volatility_20'].iloc[last_idx] if 'volatility_20' in features.columns else 0.02
        vol_ratio_feat = features['vol_ratio_20'].iloc[last_idx] if 'vol_ratio_20' in features.columns else 1.0

        direction = 0.0
        confidence = 0.0

        # Scalping logic: look for quick momentum with volume confirmation
        has_momentum = abs(mom_1) > self.min_momentum
        has_volume = vol_ratio > 1.2
        has_volatility = vol_ratio_feat > 1.3

        if has_momentum and has_volume:
            # Momentum with volume confirmation
            if mom_1 > self.min_momentum and mom_3 > 0 and rsi < 70:
                # Bullish momentum, not overbought
                direction = 1.0
                confidence = min(1.0, abs(mom_1) / (self.min_momentum * 5))
            elif mom_1 < -self.min_momentum and mom_3 < 0 and rsi > 30:
                # Bearish momentum, not oversold
                direction = -1.0
                confidence = min(1.0, abs(mom_1) / (self.min_momentum * 5))
        elif has_volatility and has_volume:
            # Volatility breakout
            if mom_1 > self.min_momentum * 2 and vol_ratio_feat > 1.5:
                # Upside breakout
                direction = 1.0
                confidence = min(0.8, abs(mom_1) / 0.02)
            elif mom_1 < -self.min_momentum * 2 and vol_ratio_feat > 1.5:
                # Downside breakout
                direction = -1.0
                confidence = min(0.8, abs(mom_1) / 0.02)
        elif rsi < 25 and mom_1 > 0:
            # Oversold bounce
            direction = 1.0
            confidence = min(0.5, (25 - rsi) / 25)
        elif rsi > 75 and mom_1 < 0:
            # Overbought pullback
            direction = -1.0
            confidence = min(0.5, (rsi - 75) / 25)
        else:
            # No clear scalping signal
            direction = 0.0
            confidence = 0.1

        # Scale confidence by ATR (higher ATR = more potential profit but more risk)
        if direction != 0:
            atr_factor = min(1.0, atr_percent / 0.5)
            confidence *= atr_factor

        timestamp = market_data.index[-1].timestamp() * 1000 if hasattr(market_data.index[-1], 'timestamp') else 0

        return Signal(
            strategy_name=self.name,
            timestamp=int(timestamp),
            symbol=self._extract_symbol(market_data),
            direction=direction,
            confidence=confidence,
            expected_return=mom_1 * 2 * direction,  # Expect momentum to continue short-term
            expected_risk=atr_percent * 0.01 * self.stop_loss_atr,
            metadata={
                'mom_1': float(mom_1),
                'mom_3': float(mom_3),
                'rsi': float(rsi),
                'vol_ratio': float(vol_ratio),
                'atr_percent': float(atr_percent),
                'vol_ratio_feat': float(vol_ratio_feat),
            }
        )

    def get_requirements(self) -> Dict[str, Any]:
        return {
            'features': ['return_1', 'return_3', 'volume_ratio_20', 'volume_change_5',
                        'rsi_14', 'atr_percent', 'volatility_20', 'vol_ratio_20'],
            'timeframes': ['1m', '5m', '1h'],
            'min_history': 14,
        }
