"""Alpha Research Framework - Automated alpha discovery, backtesting, and factor analysis."""

from src.alpha_research.alpha_factory import AlphaFactory, AlphaSignal, AlphaFactor, FactorType
from src.alpha_research.factor_library import FactorLibrary, FactorDefinition, FactorUniverse
from src.alpha_research.backtest_engine import AlphaBacktestEngine, BacktestResult, PerformanceMetrics

__all__ = [
    "AlphaFactory",
    "AlphaSignal",
    "AlphaFactor",
    "FactorType",
    "FactorLibrary",
    "FactorDefinition",
    "FactorUniverse",
    "AlphaBacktestEngine",
    "BacktestResult",
    "PerformanceMetrics",
]
