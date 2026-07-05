"""
Factor Library
==============
A comprehensive library of alpha factor definitions, factor universes,
and factor combination strategies. Provides pre-built factor templates
and tools for factor research.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Callable

import numpy as np
import pandas as pd

from src.alpha_research.alpha_factory import AlphaFactor, FactorType, FactorTransform

logger = logging.getLogger(__name__)


class FactorUniverse(Enum):
    """Pre-defined factor universes for different trading styles."""
    TREND_FOLLOWING = "trend_following"
    MEAN_REVERSION = "mean_reversion"
    VOLATILITY_TRADING = "volatility_trading"
    LIQUIDITY_PROVISION = "liquidity_provision"
    EVENT_DRIVEN = "event_driven"
    CARRY_TRADING = "carry_trading"
    ALL_WEATHER = "all_weather"
    CUSTOM = "custom"


@dataclass
class FactorDefinition:
    """Complete definition of a factor including computation logic."""
    factor: AlphaFactor
    computation_fn: Optional[Callable] = None
    data_requirements: List[str] = field(default_factory=list)
    min_history_days: int = 30
    rebalance_frequency: str = "daily"  # daily, weekly, monthly
    universe: FactorUniverse = FactorUniverse.CUSTOM
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "factor": self.factor.to_dict(),
            "data_requirements": self.data_requirements,
            "min_history_days": self.min_history_days,
            "rebalance_frequency": self.rebalance_frequency,
            "universe": self.universe.value,
        }


class FactorLibrary:
    """
    Library of pre-built alpha factors and factor universes.
    
    Features:
    - Pre-built factor templates for common strategies
    - Factor universe definitions for different trading styles
    - Factor combination recipes
    - Factor cloning and customization
    - Factor performance benchmarks
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._config = config or {}
        self._definitions: Dict[str, FactorDefinition] = {}
        self._universes: Dict[FactorUniverse, List[str]] = {}
        
        self._initialize_library()

    def _initialize_library(self):
        """Initialize the factor library with pre-built definitions."""
        self._register_trend_following_factors()
        self._register_mean_reversion_factors()
        self._register_volatility_factors()
        self._register_liquidity_factors()
        self._register_cross_asset_factors()
        self._register_microstructure_factors()
        self._register_universes()

    def _register_trend_following_factors(self):
        """Register trend-following factors."""
        factors = [
            FactorDefinition(
                factor=AlphaFactor(
                    "ema_cross_12_26", FactorType.MOMENTUM,
                    "EMA 12/26 crossover signal",
                    transform=FactorTransform.SIGN,
                    half_life_days=30,
                ),
                data_requirements=["close"],
                min_history_days=30,
                universe=FactorUniverse.TREND_FOLLOWING,
            ),
            FactorDefinition(
                factor=AlphaFactor(
                    "macd_signal", FactorType.MOMENTUM,
                    "MACD line - signal line",
                    transform=FactorTransform.ZSCORE,
                    half_life_days=30,
                ),
                data_requirements=["close"],
                min_history_days=30,
                universe=FactorUniverse.TREND_FOLLOWING,
            ),
            FactorDefinition(
                factor=AlphaFactor(
                    "adx_trend_strength", FactorType.MOMENTUM,
                    "ADX trend strength indicator",
                    transform=FactorTransform.RAW,
                    half_life_days=60,
                ),
                data_requirements=["high", "low", "close"],
                min_history_days=30,
                universe=FactorUniverse.TREND_FOLLOWING,
            ),
            FactorDefinition(
                factor=AlphaFactor(
                    "trend_strength_ma", FactorType.MOMENTUM,
                    "Price distance from 200-day MA",
                    transform=FactorTransform.ZSCORE,
                    half_life_days=90,
                ),
                data_requirements=["close"],
                min_history_days=200,
                universe=FactorUniverse.TREND_FOLLOWING,
            ),
        ]
        for f in factors:
            self._definitions[f.factor.name] = f

    def _register_mean_reversion_factors(self):
        """Register mean reversion factors."""
        factors = [
            FactorDefinition(
                factor=AlphaFactor(
                    "rsi_oversold", FactorType.MEAN_REVERSION,
                    "RSI oversold/overbought signal",
                    transform=FactorTransform.ZSCORE,
                    half_life_days=15,
                ),
                data_requirements=["close"],
                min_history_days=20,
                universe=FactorUniverse.MEAN_REVERSION,
            ),
            FactorDefinition(
                factor=AlphaFactor(
                    "bb_position", FactorType.MEAN_REVERSION,
                    "Position within Bollinger Bands",
                    transform=FactorTransform.RAW,
                    half_life_days=20,
                ),
                data_requirements=["close"],
                min_history_days=20,
                universe=FactorUniverse.MEAN_REVERSION,
            ),
            FactorDefinition(
                factor=AlphaFactor(
                    "stochastic_kd", FactorType.MEAN_REVERSION,
                    "Stochastic %K - %D crossover",
                    transform=FactorTransform.ZSCORE,
                    half_life_days=15,
                ),
                data_requirements=["high", "low", "close"],
                min_history_days=20,
                universe=FactorUniverse.MEAN_REVERSION,
            ),
            FactorDefinition(
                factor=AlphaFactor(
                    "williams_r", FactorType.MEAN_REVERSION,
                    "Williams %R overbought/oversold",
                    transform=FactorTransform.ZSCORE,
                    half_life_days=15,
                ),
                data_requirements=["high", "low", "close"],
                min_history_days=20,
                universe=FactorUniverse.MEAN_REVERSION,
            ),
        ]
        for f in factors:
            self._definitions[f.factor.name] = f

    def _register_volatility_factors(self):
        """Register volatility factors."""
        factors = [
            FactorDefinition(
                factor=AlphaFactor(
                    "atr_ratio", FactorType.VOLATILITY,
                    "ATR relative to price",
                    transform=FactorTransform.ZSCORE,
                    half_life_days=30,
                ),
                data_requirements=["high", "low", "close"],
                min_history_days=20,
                universe=FactorUniverse.VOLATILITY_TRADING,
            ),
            FactorDefinition(
                factor=AlphaFactor(
                    "vol_regime_change", FactorType.VOLATILITY,
                    "Change in volatility regime",
                    transform=FactorTransform.SIGN,
                    half_life_days=20,
                ),
                data_requirements=["close"],
                min_history_days=60,
                universe=FactorUniverse.VOLATILITY_TRADING,
            ),
            FactorDefinition(
                factor=AlphaFactor(
                    "kurtosis_60d", FactorType.VOLATILITY,
                    "60-day return kurtosis (tail risk)",
                    transform=FactorTransform.ZSCORE,
                    half_life_days=90,
                ),
                data_requirements=["close"],
                min_history_days=60,
                universe=FactorUniverse.VOLATILITY_TRADING,
            ),
        ]
        for f in factors:
            self._definitions[f.factor.name] = f

    def _register_liquidity_factors(self):
        """Register liquidity factors."""
        factors = [
            FactorDefinition(
                factor=AlphaFactor(
                    "amihud_illiquidity", FactorType.VOLUME,
                    "Amihud illiquidity ratio",
                    transform=FactorTransform.ZSCORE,
                    half_life_days=30,
                ),
                data_requirements=["close", "volume"],
                min_history_days=20,
                universe=FactorUniverse.LIQUIDITY_PROVISION,
            ),
            FactorDefinition(
                factor=AlphaFactor(
                    "turnover_ratio", FactorType.VOLUME,
                    "Volume / market cap proxy",
                    transform=FactorTransform.ZSCORE,
                    half_life_days=30,
                ),
                data_requirements=["close", "volume"],
                min_history_days=20,
                universe=FactorUniverse.LIQUIDITY_PROVISION,
            ),
            FactorDefinition(
                factor=AlphaFactor(
                    "bid_ask_spread_est", FactorType.MICROSTRUCTURE,
                    "Estimated bid-ask spread from high-low",
                    transform=FactorTransform.ZSCORE,
                    half_life_days=20,
                ),
                data_requirements=["high", "low"],
                min_history_days=20,
                universe=FactorUniverse.LIQUIDITY_PROVISION,
            ),
        ]
        for f in factors:
            self._definitions[f.factor.name] = f

    def _register_cross_asset_factors(self):
        """Register cross-asset factors."""
        factors = [
            FactorDefinition(
                factor=AlphaFactor(
                    "eth_btc_ratio", FactorType.CROSS_ASSET,
                    "ETH/BTC ratio trend",
                    transform=FactorTransform.ZSCORE,
                    half_life_days=60,
                ),
                data_requirements=["close"],
                min_history_days=30,
                universe=FactorUniverse.ALL_WEATHER,
            ),
            FactorDefinition(
                factor=AlphaFactor(
                    "defi_tvl_momentum", FactorType.CROSS_ASSET,
                    "DeFi TVL momentum for ecosystem tokens",
                    transform=FactorTransform.ZSCORE,
                    half_life_days=60,
                ),
                data_requirements=[],
                min_history_days=30,
                universe=FactorUniverse.ALL_WEATHER,
            ),
        ]
        for f in factors:
            self._definitions[f.factor.name] = f

    def _register_microstructure_factors(self):
        """Register microstructure factors."""
        factors = [
            FactorDefinition(
                factor=AlphaFactor(
                    "order_flow_imbalance", FactorType.MICROSTRUCTURE,
                    "Order flow imbalance signal",
                    transform=FactorTransform.ZSCORE,
                    half_life_days=10,
                ),
                data_requirements=["trades"],
                min_history_days=5,
                universe=FactorUniverse.EVENT_DRIVEN,
            ),
            FactorDefinition(
                factor=AlphaFactor(
                    "tick_rule_imbalance", FactorType.MICROSTRUCTURE,
                    "Tick rule trade imbalance",
                    transform=FactorTransform.ZSCORE,
                    half_life_days=10,
                ),
                data_requirements=["trades"],
                min_history_days=5,
                universe=FactorUniverse.EVENT_DRIVEN,
            ),
        ]
        for f in factors:
            self._definitions[f.factor.name] = f

    def _register_universes(self):
        """Register factor universe groupings."""
        self._universes = {
            FactorUniverse.TREND_FOLLOWING: [
                "ema_cross_12_26", "macd_signal", "adx_trend_strength",
                "trend_strength_ma", "momentum_1m", "momentum_3m",
                "momentum_6m",
            ],
            FactorUniverse.MEAN_REVERSION: [
                "rsi_oversold", "bb_position", "stochastic_kd",
                "williams_r", "mean_rev_5d", "mean_rev_10d",
                "bollinger_squeeze",
            ],
            FactorUniverse.VOLATILITY_TRADING: [
                "atr_ratio", "vol_regime_change", "kurtosis_60d",
                "volatility_20d", "volatility_of_vol", "skewness_20d",
            ],
            FactorUniverse.LIQUIDITY_PROVISION: [
                "amihud_illiquidity", "turnover_ratio", "bid_ask_spread_est",
                "volume_ratio", "dollar_volume", "volume_std",
            ],
            FactorUniverse.EVENT_DRIVEN: [
                "order_flow_imbalance", "tick_rule_imbalance",
                "btc_correlation", "eth_correlation",
            ],
            FactorUniverse.CARRY_TRADING: [
                "eth_btc_ratio", "gold_ratio",
            ],
            FactorUniverse.ALL_WEATHER: [
                "momentum_3m", "mean_rev_10d", "volatility_20d",
                "volume_ratio", "btc_correlation", "regime_stability",
                "eth_btc_ratio", "dxy_sensitivity",
            ],
        }

    def get_factor(self, name: str) -> Optional[FactorDefinition]:
        """Get a factor definition by name."""
        return self._definitions.get(name)

    def get_universe_factors(self, universe: FactorUniverse) -> List[FactorDefinition]:
        """Get all factor definitions for a universe."""
        factor_names = self._universes.get(universe, [])
        return [
            self._definitions[name]
            for name in factor_names
            if name in self._definitions
        ]

    def get_universe_factor_names(self, universe: FactorUniverse) -> List[str]:
        """Get factor names for a universe."""
        return self._universes.get(universe, [])

    def create_custom_universe(
        self, name: str, factor_names: List[str]
    ) -> FactorUniverse:
        """Create a custom factor universe."""
        # Register as custom
        self._universes[FactorUniverse.CUSTOM] = factor_names
        logger.info("Created custom universe '%s' with %d factors", name, len(factor_names))
        return FactorUniverse.CUSTOM

    def clone_factor(
        self, source_name: str, new_name: str,
        overrides: Optional[Dict[str, Any]] = None
    ) -> Optional[FactorDefinition]:
        """Clone and customize an existing factor definition."""
        source = self._definitions.get(source_name)
        if not source:
            logger.warning("Source factor %s not found", source_name)
            return None
        
        # Deep clone
        new_factor = AlphaFactor(
            name=new_name,
            factor_type=source.factor.factor_type,
            description=source.factor.description,
            transform=source.factor.transform,
            weight=source.factor.weight,
            half_life_days=source.factor.half_life_days,
            params=dict(source.factor.params),
        )
        
        # Apply overrides
        if overrides:
            for key, value in overrides.items():
                if hasattr(new_factor, key):
                    setattr(new_factor, key, value)
        
        definition = FactorDefinition(
            factor=new_factor,
            data_requirements=list(source.data_requirements),
            min_history_days=source.min_history_days,
            rebalance_frequency=source.rebalance_frequency,
            universe=source.universe,
        )
        
        self._definitions[new_name] = definition
        logger.info("Cloned factor %s -> %s", source_name, new_name)
        return definition

    def get_all_definitions(self) -> Dict[str, FactorDefinition]:
        """Get all factor definitions."""
        return dict(self._definitions)

    def get_definitions_by_type(self, factor_type: FactorType) -> List[FactorDefinition]:
        """Get all factor definitions of a specific type."""
        return [
            f for f in self._definitions.values()
            if f.factor.factor_type == factor_type
        ]

    def get_definitions_by_universe(self, universe: FactorUniverse) -> List[FactorDefinition]:
        """Get all factor definitions in a universe."""
        return self.get_universe_factors(universe)

    def get_status(self) -> Dict[str, Any]:
        """Get library status."""
        return {
            "total_definitions": len(self._definitions),
            "universes": {
                u.value: len(factors)
                for u, factors in self._universes.items()
            },
            "factor_types": {
                t.value: sum(
                    1 for f in self._definitions.values()
                    if f.factor.factor_type == t
                )
                for t in FactorType
            },
        }
