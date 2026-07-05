"""
Mean Reversion Strategy.

Identifies overbought/oversold conditions using Bollinger Bands,
RSI, and price position to generate mean reversion signals.
"""

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from .base_strategy import BaseStrategy, Signal


class MeanReversionStrategy(BaseStrategy):
    """Strategy that trades mean reversion of price to its moving average."""

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        params = params or {}
        name = params.get("name", "mean_reversion")
        super().__init__(name, params)
        self.lookback = params.get("lookback", 20)
        self.entry_zscore = params.get("entry_zscore", -2.0)
        self.exit_zscore = params.get("exit_zscore", -0.5)

    def generate_signal(self, market_data: pd.DataFrame, features: pd.DataFrame) -> Signal:
        if market_data.empty or features.empty:
            return Signal(self.name, 0, "", 0, 0.0)

        close = market_data['close'].values
        last_idx = -1

        # 1. Bollinger Band position
        bb_position = features['bb_position_20'].iloc[last_idx] if 'bb_position_20' in features.columns else 0.5

        # 2. RSI for overbought/oversold
        rsi = features['rsi_14'].iloc[last_idx] if 'rsi_14' in features.columns else 50

        # 3. Stochastic oscillator
        stoch_k = features['stoch_k_14'].iloc[last_idx] if 'stoch_k_14' in features.columns else 50
        stoch_d = features['stoch_d_14'].iloc[last_idx] if 'stoch_d_14' in features.columns else 50

        # 4. Price position within recent range
        price_position = features['price_position_20'].iloc[last_idx] if 'price_position_20' in features.columns else 0.5

        # 5. Mean reversion score
        # Low BB position + low RSI = oversold (long signal)
        # High BB position + high RSI = overbought (short signal)
        reversion_score = (0.5 - bb_position) * 0.4 + (50 - rsi) / 100 * 0.3 + (0.5 - price_position) * 0.3

        # Z-score normalization
        if 'return_1' in features.columns:
            returns = features['return_1'].dropna().values
            if len(returns) > 10:
                z = (reversion_score - np.mean(returns[-self.lookback:])) / (np.std(returns[-self.lookback:]) + 1e-10)
            else:
                z = reversion_score * 10
        else:
            z = reversion_score * 10

        # Direction decision
        direction = 0.0
        confidence = 0.0

        if z > -self.entry_zscore and rsi < 30 and bb_position < 0.2:
            # Oversold - go long
            direction = 1.0
            confidence = min(1.0, abs(z) / 3.0)
        elif z < -self.entry_zscore and rsi > 70 and bb_position > 0.8:
            # Overbought - go short
            direction = -1.0
            confidence = min(1.0, abs(z) / 3.0)
        elif abs(z) < abs(self.exit_zscore):
            # Price reverted to mean
            direction = 0.0
            confidence = 0.0
        else:
            direction = -np.sign(z) * 0.5
            confidence = min(0.5, abs(z) / 4.0)

        timestamp = market_data.index[-1].timestamp() * 1000 if hasattr(market_data.index[-1], 'timestamp') else 0

        return Signal(
            strategy_name=self.name,
            timestamp=int(timestamp),
            symbol=self._extract_symbol(market_data),
            direction=direction,
            confidence=confidence,
            expected_return=-reversion_score,  # Expect reversion
            expected_risk=abs(bb_position - 0.5) * 2,
            metadata={
                'z_score': float(z),
                'rsi': float(rsi),
                'bb_position': float(bb_position),
                'reversion_score': float(reversion_score),
                'stoch_k': float(stoch_k),
                'stoch_d': float(stoch_d),
            }
        )

    def get_requirements(self) -> Dict[str, Any]:
        return {
            "features": ["bb_position_20", "rsi_14", "price_position_20", "stoch_k_14", "stoch_d_14"],
            "market_data": ["close"],
            "min_history": self.lookback,
        }
