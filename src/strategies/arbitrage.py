"""
S8: Arbitrage Strategy
======================
Detects and signals cross-exchange arbitrage opportunities.
Monitors price divergences between exchanges and generates signals
when spreads exceed thresholds. Uses basis/funding rate data when available.
"""

import numpy as np
import pandas as pd
from typing import Any, Dict, Optional

from .base_strategy import BaseStrategy, Signal


class ArbitrageStrategy(BaseStrategy):
    """
    Cross-exchange arbitrage detection strategy.

    Since live multi-exchange data may not always be available, this strategy
    uses on-chain signals, funding rate divergences, and volatility patterns
    as proxies for arbitrage opportunities.

    Features used:
    - Funding rate (basis) for perpetual vs spot divergence
    - Volatility for opportunity detection
    - Volume spikes for execution feasibility
    - Price deviation from moving average
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__("arbitrage", params)
        self.min_spread_bps = self.params.get("min_spread_bps", 10)
        self.max_position_usd = self.params.get("max_position_usd", 5000)
        self.funding_rate_threshold = self.params.get("funding_rate_threshold", 0.0001)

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

        # 1. Check for basis/funding rate divergence
        funding_rate = features['funding_rate'].iloc[last_idx] if 'funding_rate' in features.columns else 0.0
        basis = features['basis'].iloc[last_idx] if 'basis' in features.columns else 0.0

        # 2. Volatility check - arbitrage opportunities increase with vol
        volatility = features['volatility_20'].iloc[last_idx] if 'volatility_20' in features.columns else 0.02
        vol_ratio = features['vol_ratio_20'].iloc[last_idx] if 'vol_ratio_20' in features.columns else 1.0

        # 3. Volume confirmation
        volume_change = features['volume_change_5'].iloc[last_idx] if 'volume_change_5' in features.columns else 0.0
        vol_ratio_20 = features['volume_ratio_20'].iloc[last_idx] if 'volume_ratio_20' in features.columns else 1.0

        # 4. Price deviation from mean (potential arbitrage signal)
        price_to_sma = features['price_to_sma_20'].iloc[last_idx] if 'price_to_sma_20' in features.columns else 0.0

        # 5. RSI for market regime
        rsi = features['rsi_14'].iloc[last_idx] if 'rsi_14' in features.columns else 50

        direction = 0.0
        confidence = 0.0

        # Detect arbitrage signals
        # High funding rate + price deviation = potential arbitrage
        has_funding_signal = abs(funding_rate) > self.funding_rate_threshold
        has_basis_signal = abs(basis) > 0.001
        has_vol_signal = vol_ratio > 1.5 and volatility > 0.02
        has_volume_signal = vol_ratio_20 > 1.5

        if has_funding_signal and has_volume_signal:
            # Funding rate arbitrage opportunity
            if funding_rate > self.funding_rate_threshold:
                # Positive funding = shorts paying longs -> go short futures, long spot
                direction = -1.0
                confidence = min(1.0, abs(funding_rate) / (self.funding_rate_threshold * 5))
            elif funding_rate < -self.funding_rate_threshold:
                # Negative funding = longs paying shorts -> go long futures, short spot
                direction = 1.0
                confidence = min(1.0, abs(funding_rate) / (self.funding_rate_threshold * 5))
        elif has_basis_signal and has_vol_signal:
            # Basis arbitrage
            if basis > 0.001 and rsi > 70:
                # Premium in futures - short
                direction = -1.0
                confidence = min(1.0, abs(basis) * 100)
            elif basis < -0.001 and rsi < 30:
                # Discount in futures - long
                direction = 1.0
                confidence = min(1.0, abs(basis) * 100)
        elif abs(price_to_sma) > 0.03 and has_volume_signal:
            # Price deviation with volume - potential arbitrage
            if price_to_sma > 0.03:
                # Price above mean - short
                direction = -1.0
                confidence = min(0.6, abs(price_to_sma) * 10)
            elif price_to_sma < -0.03:
                # Price below mean - long
                direction = 1.0
                confidence = min(0.6, abs(price_to_sma) * 10)
        else:
            # No clear arbitrage signal
            direction = 0.0
            confidence = 0.2

        timestamp = market_data.index[-1].timestamp() * 1000 if hasattr(market_data.index[-1], 'timestamp') else 0

        return Signal(
            strategy_name=self.name,
            timestamp=int(timestamp),
            symbol=self._extract_symbol(market_data),
            direction=direction,
            confidence=confidence,
            expected_return=abs(price_to_sma) * 0.5 * direction,  # Expect 50% of deviation to revert
            expected_risk=volatility * 2,
            metadata={
                'funding_rate': float(funding_rate),
                'basis': float(basis),
                'price_deviation': float(price_to_sma),
                'vol_ratio': float(vol_ratio),
                'signal_type': 'funding' if has_funding_signal else ('basis' if has_basis_signal else 'deviation'),
            }
        )

    def get_requirements(self) -> Dict[str, Any]:
        return {
            'features': ['funding_rate', 'basis', 'volatility_20', 'vol_ratio_20',
                        'volume_change_5', 'volume_ratio_20', 'price_to_sma_20', 'rsi_14'],
            'timeframes': ['1h'],
            'min_history': 20,
        }
