"""
Macro Data Collector
====================
Collects and analyzes macroeconomic data for trading signals:
- Interest rates (Fed funds rate, central bank rates)
- Inflation metrics (CPI, PCE, core inflation)
- Employment data (NFP, unemployment rate)
- GDP growth
- DXY (US Dollar Index)
- Treasury yields (2Y, 10Y, yield curve)
- Commodity prices (gold, oil)
- VIX (volatility index)
- Global PMI data
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class MacroIndicatorType(Enum):
    """Types of macroeconomic indicators."""
    INTEREST_RATE = "interest_rate"
    INFLATION = "inflation"
    EMPLOYMENT = "employment"
    GDP = "gdp"
    DXY = "dxy"
    TREASURY_YIELD = "treasury_yield"
    YIELD_CURVE = "yield_curve"
    COMMODITY = "commodity"
    VIX = "vix"
    PMI = "pmi"
    CENTRAL_BANK_BALANCE = "central_bank_balance"
    CONSUMER_SENTIMENT = "consumer_sentiment"


class MacroRegime(Enum):
    """Macroeconomic regimes."""
    EXPANSION = "expansion"           # High growth, moderate inflation
    STAGFLATION = "stagflation"       # Low growth, high inflation
    RECESSION = "recession"           # Negative growth
    DISINFLATION = "disinflation"     # Growth slowing, inflation falling
    GOLDILOCKS = "goldilocks"         # Moderate growth, low inflation
    CRISIS = "crisis"                 # Financial crisis conditions


@dataclass
class MacroIndicator:
    """A single macroeconomic indicator observation."""
    timestamp: datetime
    indicator_type: MacroIndicatorType
    name: str
    value: float
    previous_value: Optional[float] = None
    forecast: Optional[float] = None
    surprise: Optional[float] = None  # Actual - Forecast
    unit: str = ""
    region: str = "global"
    source: str = "simulated"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "indicator_type": self.indicator_type.value,
            "name": self.name,
            "value": self.value,
            "previous_value": self.previous_value,
            "forecast": self.forecast,
            "surprise": self.surprise,
            "unit": self.unit,
            "region": self.region,
            "source": self.source,
            "metadata": self.metadata,
        }


class MacroDataCollector:
    """
    Collects and analyzes macroeconomic data for regime identification
    and trading signal generation.
    
    Features:
    - Central bank rate monitoring (Fed, ECB, BOJ, BOE)
    - Inflation trend analysis
    - Yield curve slope and inversion detection
    - Dollar strength index tracking
    - Risk-on/risk-off regime detection
    - Economic surprise index
    - Cross-asset correlation analysis
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._config = config or {}
        
        # Tracked indicators
        self._indicators: List[MacroIndicator] = []
        self._max_records = self._config.get("max_records", 10000)
        
        # Regions to track
        self._regions = self._config.get("regions", [
            "US", "EU", "UK", "JP", "CN",
        ])
        
        # API configuration
        self._providers = self._config.get("providers", {
            "fred": {"enabled": False, "api_key": ""},
            "econdb": {"enabled": False, "api_key": ""},
            "world_bank": {"enabled": False, "api_key": ""},
        })
        
        # Current macro regime estimate
        self._current_regime: Optional[MacroRegime] = None
        self._regime_confidence: float = 0.0
        
        logger.info(
            "MacroDataCollector initialized with %d regions",
            len(self._regions),
        )

    async def collect_all(self) -> Dict[str, Any]:
        """Collect all macro indicators."""
        results = {}
        
        # US indicators
        results["US"] = await self._collect_us_indicators()
        
        # Global indicators
        results["global"] = await self._collect_global_indicators()
        
        # Update regime estimate
        self._estimate_macro_regime()
        
        return results

    async def _collect_us_indicators(self) -> Dict[str, Any]:
        """Collect US-specific macro indicators."""
        indicators = {}
        
        # Fed Funds Rate
        indicators["fed_rate"] = await self._get_fed_funds_rate()
        
        # CPI Inflation
        indicators["cpi"] = await self._get_cpi()
        indicators["core_cpi"] = await self._get_core_cpi()
        
        # Employment
        indicators["unemployment"] = await self._get_unemployment_rate()
        indicators["nfp"] = await self._get_non_farm_payrolls()
        
        # GDP
        indicators["gdp_growth"] = await self._get_gdp_growth()
        
        # Treasury yields
        indicators["treasury_2y"] = await self._get_treasury_yield(2)
        indicators["treasury_10y"] = await self._get_treasury_yield(10)
        indicators["yield_curve"] = (
            indicators["treasury_10y"] - indicators["treasury_2y"]
        )
        
        # DXY
        indicators["dxy"] = await self._get_dxy()
        
        # VIX
        indicators["vix"] = await self._get_vix()
        
        return indicators

    async def _collect_global_indicators(self) -> Dict[str, Any]:
        """Collect global macro indicators."""
        indicators = {}
        
        # Gold price
        indicators["gold"] = await self._get_gold_price()
        
        # Oil price
        indicators["oil"] = await self._get_oil_price()
        
        # Global PMI
        indicators["global_pmi"] = await self._get_global_pmi()
        
        # Central bank rates
        for region in self._regions:
            if region != "US":
                indicators[f"{region.lower()}_rate"] = await self._get_central_bank_rate(region)
        
        return indicators

    async def _get_fed_funds_rate(self) -> float:
        """Get current Fed Funds Rate."""
        # In production, call FRED API: https://api.stlouisfed.org/fred/series/observations
        value = np.random.uniform(4.25, 5.5)
        indicator = MacroIndicator(
            timestamp=datetime.utcnow(),
            indicator_type=MacroIndicatorType.INTEREST_RATE,
            name="Fed Funds Rate",
            value=value,
            previous_value=value + np.random.normal(0, 0.25),
            unit="%",
            region="US",
            source="simulated",
        )
        self._indicators.append(indicator)
        self._trim_storage()
        return value

    async def _get_cpi(self) -> float:
        """Get CPI inflation rate (YoY %)."""
        value = np.random.uniform(2.0, 4.0)
        indicator = MacroIndicator(
            timestamp=datetime.utcnow(),
            indicator_type=MacroIndicatorType.INFLATION,
            name="CPI YoY",
            value=value,
            previous_value=value + np.random.normal(0, 0.3),
            forecast=value + np.random.normal(0, 0.2),
            surprise=np.random.normal(0, 0.2),
            unit="%",
            region="US",
            source="simulated",
        )
        self._indicators.append(indicator)
        self._trim_storage()
        return value

    async def _get_core_cpi(self) -> float:
        """Get Core CPI (ex-food & energy, YoY %)."""
        value = np.random.uniform(2.0, 3.5)
        indicator = MacroIndicator(
            timestamp=datetime.utcnow(),
            indicator_type=MacroIndicatorType.INFLATION,
            name="Core CPI YoY",
            value=value,
            previous_value=value + np.random.normal(0, 0.2),
            unit="%",
            region="US",
            source="simulated",
        )
        self._indicators.append(indicator)
        self._trim_storage()
        return value

    async def _get_unemployment_rate(self) -> float:
        """Get unemployment rate (%)."""
        value = np.random.uniform(3.5, 5.0)
        indicator = MacroIndicator(
            timestamp=datetime.utcnow(),
            indicator_type=MacroIndicatorType.EMPLOYMENT,
            name="Unemployment Rate",
            value=value,
            previous_value=value + np.random.normal(0, 0.1),
            unit="%",
            region="US",
            source="simulated",
        )
        self._indicators.append(indicator)
        self._trim_storage()
        return value

    async def _get_non_farm_payrolls(self) -> float:
        """Get Non-Farm Payrolls (thousands)."""
        value = np.random.normal(200, 100)  # ~200K monthly
        indicator = MacroIndicator(
            timestamp=datetime.utcnow(),
            indicator_type=MacroIndicatorType.EMPLOYMENT,
            name="Non-Farm Payrolls",
            value=value,
            previous_value=value + np.random.normal(0, 50),
            forecast=value + np.random.normal(0, 30),
            surprise=np.random.normal(0, 30),
            unit="K",
            region="US",
            source="simulated",
        )
        self._indicators.append(indicator)
        self._trim_storage()
        return value

    async def _get_gdp_growth(self) -> float:
        """Get GDP growth rate (QoQ annualized %)."""
        value = np.random.normal(2.0, 1.5)
        indicator = MacroIndicator(
            timestamp=datetime.utcnow(),
            indicator_type=MacroIndicatorType.GDP,
            name="GDP Growth QoQ",
            value=value,
            previous_value=value + np.random.normal(0, 0.5),
            unit="%",
            region="US",
            source="simulated",
        )
        self._indicators.append(indicator)
        self._trim_storage()
        return value

    async def _get_treasury_yield(self, year: int) -> float:
        """Get US Treasury yield for a given maturity."""
        if year == 2:
            value = np.random.uniform(4.0, 5.0)
        elif year == 10:
            value = np.random.uniform(3.5, 4.5)
        else:
            value = np.random.uniform(3.0, 5.0)
        
        indicator = MacroIndicator(
            timestamp=datetime.utcnow(),
            indicator_type=MacroIndicatorType.TREASURY_YIELD,
            name=f"US {year}Y Yield",
            value=value,
            previous_value=value + np.random.normal(0, 0.1),
            unit="%",
            region="US",
            source="simulated",
        )
        self._indicators.append(indicator)
        self._trim_storage()
        return value

    async def _get_dxy(self) -> float:
        """Get US Dollar Index (DXY)."""
        value = np.random.uniform(100, 108)
        indicator = MacroIndicator(
            timestamp=datetime.utcnow(),
            indicator_type=MacroIndicatorType.DXY,
            name="US Dollar Index",
            value=value,
            previous_value=value + np.random.normal(0, 0.5),
            unit="points",
            region="US",
            source="simulated",
        )
        self._indicators.append(indicator)
        self._trim_storage()
        return value

    async def _get_vix(self) -> float:
        """Get VIX volatility index."""
        value = np.random.lognormal(mean=2.8, sigma=0.4)  # ~15-20
        indicator = MacroIndicator(
            timestamp=datetime.utcnow(),
            indicator_type=MacroIndicatorType.VIX,
            name="VIX",
            value=value,
            previous_value=value + np.random.normal(0, 2),
            unit="points",
            region="US",
            source="simulated",
        )
        self._indicators.append(indicator)
        self._trim_storage()
        return value

    async def _get_gold_price(self) -> float:
        """Get gold price (USD/oz)."""
        value = np.random.uniform(1900, 2500)
        indicator = MacroIndicator(
            timestamp=datetime.utcnow(),
            indicator_type=MacroIndicatorType.COMMODITY,
            name="Gold",
            value=value,
            previous_value=value + np.random.normal(0, 20),
            unit="USD/oz",
            region="global",
            source="simulated",
        )
        self._indicators.append(indicator)
        self._trim_storage()
        return value

    async def _get_oil_price(self) -> float:
        """Get crude oil price (USD/barrel)."""
        value = np.random.uniform(70, 120)
        indicator = MacroIndicator(
            timestamp=datetime.utcnow(),
            indicator_type=MacroIndicatorType.COMMODITY,
            name="Crude Oil (WTI)",
            value=value,
            previous_value=value + np.random.normal(0, 3),
            unit="USD/bbl",
            region="global",
            source="simulated",
        )
        self._indicators.append(indicator)
        self._trim_storage()
        return value

    async def _get_global_pmi(self) -> float:
        """Get global PMI (manufacturing)."""
        value = np.random.uniform(45, 55)
        indicator = MacroIndicator(
            timestamp=datetime.utcnow(),
            indicator_type=MacroIndicatorType.PMI,
            name="Global Manufacturing PMI",
            value=value,
            previous_value=value + np.random.normal(0, 1),
            unit="points",
            region="global",
            source="simulated",
        )
        self._indicators.append(indicator)
        self._trim_storage()
        return value

    async def _get_central_bank_rate(self, region: str) -> float:
        """Get central bank policy rate for a region."""
        rates = {
            "EU": np.random.uniform(3.0, 4.5),
            "UK": np.random.uniform(4.0, 5.5),
            "JP": np.random.uniform(-0.1, 0.5),
            "CN": np.random.uniform(3.0, 4.0),
        }
        value = rates.get(region, 3.0)
        
        indicator = MacroIndicator(
            timestamp=datetime.utcnow(),
            indicator_type=MacroIndicatorType.INTEREST_RATE,
            name=f"{region} Central Bank Rate",
            value=value,
            previous_value=value + np.random.normal(0, 0.1),
            unit="%",
            region=region,
            source="simulated",
        )
        self._indicators.append(indicator)
        self._trim_storage()
        return value

    def _estimate_macro_regime(self) -> MacroRegime:
        """
        Estimate the current macro regime based on collected indicators.
        Uses GDP growth, inflation, and yield curve as primary inputs.
        """
        # Get latest values
        gdp = self._get_latest_value(MacroIndicatorType.GDP)
        cpi = self._get_latest_value(MacroIndicatorType.INFLATION, "CPI YoY")
        yield_curve = self._get_yield_curve_slope()
        vix = self._get_latest_value(MacroIndicatorType.VIX)
        unemployment = self._get_latest_value(MacroIndicatorType.EMPLOYMENT, "Unemployment Rate")
        
        # Default to neutral if insufficient data
        if gdp is None or cpi is None:
            self._current_regime = MacroRegime.GOLDILOCKS
            self._regime_confidence = 0.3
            return self._current_regime
        
        # Crisis detection
        if vix is not None and vix > 35:
            self._current_regime = MacroRegime.CRISIS
            self._regime_confidence = min(0.9, (vix - 35) / 30)
            return self._current_regime
        
        # Recession detection
        if gdp < 0:
            if cpi > 4:
                self._current_regime = MacroRegime.STAGFLATION
                self._regime_confidence = 0.7
            else:
                self._current_regime = MacroRegime.RECESSION
                self._regime_confidence = 0.8
            return self._current_regime
        
        # Yield curve inversion (recession signal)
        if yield_curve is not None and yield_curve < -0.5:
            self._current_regime = MacroRegime.DISINFLATION
            self._regime_confidence = 0.6
            return self._current_regime
        
        # Goldilocks: moderate growth, low inflation
        if 1.5 <= gdp <= 3.5 and cpi <= 3.0:
            self._current_regime = MacroRegime.GOLDILOCKS
            self._regime_confidence = 0.7
            return self._current_regime
        
        # Expansion: strong growth
        if gdp > 3.5:
            self._current_regime = MacroRegime.EXPANSION
            self._regime_confidence = 0.6
            return self._current_regime
        
        # Default
        self._current_regime = MacroRegime.GOLDILOCKS
        self._regime_confidence = 0.4
        return self._current_regime

    def _get_latest_value(
        self, indicator_type: MacroIndicatorType, name: Optional[str] = None
    ) -> Optional[float]:
        """Get the latest value for a given indicator type."""
        relevant = [
            i for i in self._indicators
            if i.indicator_type == indicator_type
            and (name is None or i.name == name)
        ]
        if not relevant:
            return None
        return relevant[-1].value

    def _get_yield_curve_slope(self) -> Optional[float]:
        """Get 10Y-2Y yield curve slope."""
        ten_year = self._get_latest_value(
            MacroIndicatorType.TREASURY_YIELD, "US 10Y Yield"
        )
        two_year = self._get_latest_value(
            MacroIndicatorType.TREASURY_YIELD, "US 2Y Yield"
        )
        if ten_year is None or two_year is None:
            return None
        return ten_year - two_year

    def get_macro_regime(self) -> Dict[str, Any]:
        """Get the current estimated macro regime."""
        return {
            "regime": self._current_regime.value if self._current_regime else "unknown",
            "confidence": self._regime_confidence,
            "gdp_growth": self._get_latest_value(MacroIndicatorType.GDP),
            "cpi": self._get_latest_value(MacroIndicatorType.INFLATION, "CPI YoY"),
            "yield_curve_slope": self._get_yield_curve_slope(),
        }

    def get_risk_appetite(self) -> Dict[str, Any]:
        """
        Assess market risk appetite based on macro conditions.
        Returns a score from -1 (extreme risk-off) to +1 (extreme risk-on).
        """
        vix = self._get_latest_value(MacroIndicatorType.VIX)
        dxy = self._get_latest_value(MacroIndicatorType.DXY)
        yield_curve = self._get_yield_curve_slope()
        
        score = 0.0
        factors = []
        
        # VIX contribution
        if vix is not None:
            vix_score = -np.tanh((vix - 15) / 10)
            score += 0.4 * vix_score
            factors.append({"factor": "vix", "contribution": float(vix_score)})
        
        # Yield curve contribution
        if yield_curve is not None:
            yc_score = np.tanh(yield_curve)
            score += 0.3 * yc_score
            factors.append({"factor": "yield_curve", "contribution": float(yc_score)})
        
        # DXY contribution (strong dollar = risk-off for crypto)
        if dxy is not None:
            dxy_score = -np.tanh((dxy - 103) / 5)
            score += 0.3 * dxy_score
            factors.append({"factor": "dxy", "contribution": float(dxy_score)})
        
        return {
            "score": float(np.clip(score, -1, 1)),
            "label": "risk_on" if score > 0.2 else ("risk_off" if score < -0.2 else "neutral"),
            "factors": factors,
        }

    def get_economic_surprise_index(self) -> float:
        """
        Calculate an economic surprise index based on recent data surprises.
        Positive = data beating expectations (bullish).
        Negative = data missing expectations (bearish).
        """
        surprises = [
            i.surprise for i in self._indicators
            if i.surprise is not None
        ]
        if not surprises:
            return 0.0
        
        # Weighted average with recency bias
        weights = np.linspace(0.5, 1.0, len(surprises))
        weighted_surprise = np.average(surprises, weights=weights)
        
        return float(np.tanh(weighted_surprise))

    def get_correlation_with_macro(
        self, asset_returns: np.ndarray, indicator_name: str, lookback: int = 252
    ) -> float:
        """
        Calculate correlation between asset returns and a macro indicator.
        Useful for understanding macro sensitivity of the portfolio.
        """
        indicator_values = [
            i.value for i in self._indicators
            if i.name == indicator_name
        ][-lookback:]
        
        if len(indicator_values) < 20 or len(asset_returns) < 20:
            return 0.0
        
        min_len = min(len(indicator_values), len(asset_returns))
        corr = np.corrcoef(
            indicator_values[-min_len:], asset_returns[-min_len:]
        )
        return float(corr[0, 1])

    def get_status(self) -> Dict[str, Any]:
        """Get collector status."""
        return {
            "regions_tracked": self._regions,
            "total_indicators": len(self._indicators),
            "current_regime": self._current_regime.value if self._current_regime else "unknown",
            "regime_confidence": self._regime_confidence,
            "providers_configured": len(self._providers),
        }

    def reset(self):
        """Reset all collected data."""
        self._indicators.clear()
        self._current_regime = None
        self._regime_confidence = 0.0

    def _trim_storage(self):
        """Trim storage to max_records."""
        while len(self._indicators) > self._max_records:
            self._indicators.pop(0)
