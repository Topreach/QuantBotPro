#!/usr/bin/env python3
"""
Backtesting Script
==================
Runs historical backtests for strategy evaluation and parameter optimization.

Usage:
    python scripts/backtest.py --config config/backtest.yaml --start 2024-01-01 --end 2024-03-01
    python scripts/backtest.py --strategy momentum --symbol BTCUSDT --start 2024-01-01 --days 90
    python scripts/backtest.py --optimize --strategy mean_reversion --param-grid '{"lookback": [10, 20, 30]}'
"""

import argparse
import asyncio
import json
import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.ingestion.binance_connector import BinanceConnector
from src.data.features.feature_engine import FeatureEngine
from src.regime.bayesian_gmm import BayesianGMM
from src.regime.structural_breaks import StructuralBreakDetector
from src.expectation.drift_engine import DriftEngine
from src.strategies.base_strategy import BaseStrategy
from src.strategies.momentum import MomentumStrategy
from src.strategies.mean_reversion import MeanReversionStrategy
from src.strategies.liquidation import LiquidationStrategy
from src.strategies.basis_carry import BasisCarryStrategy
from src.strategies.gamma_scalping import GammaScalpingStrategy
from src.strategies.cash import CashStrategy
from src.selection.strategy_selector import StrategySelector
from src.portfolio.allocator import UncertaintyAwareAllocator
from src.portfolio.risk_governor import RiskGovernor
from src.portfolio.position_manager import PositionManager
from src.monitoring.structured_logger import StructuredLogger

logger = StructuredLogger().get_logger("backtest", "scripts")


class BacktestEngine:
    """Historical backtesting engine for strategy evaluation."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.initial_capital = config.get("initial_capital", 100_000.0)
        self.capital = self.initial_capital
        self.equity_curve: List[float] = []
        self.timestamps: List[int] = []

        # Initialize components
        self.feature_engine = FeatureEngine(config.get("features", {}))
        self.drift_engine = DriftEngine(config=config.get("drift", {}))
        self.strategy_selector = StrategySelector(
            drift_engine=self.drift_engine,
            config=config.get("selection", {}),
        )
        self.allocator = UncertaintyAwareAllocator(config=config.get("allocator", {}))
        self.risk_governor = RiskGovernor(config.get("risk", {}))
        self.position_manager = PositionManager()

        # Register strategies
        self._register_strategies(config.get("strategies", {}))

        # Performance tracking
        self.trades: List[Dict[str, Any]] = []
        self.daily_returns: List[float] = []

    def _register_strategies(self, strategy_config: Dict[str, Any]):
        """Register enabled strategies."""
        strategy_map = {
            "momentum": MomentumStrategy,
            "mean_reversion": MeanReversionStrategy,
            "liquidation": LiquidationStrategy,
            "basis_carry": BasisCarryStrategy,
            "gamma_scalping": GammaScalpingStrategy,
            "cash": CashStrategy,
        }
        enabled = strategy_config.get("enabled", list(strategy_map.keys()))
        for name in enabled:
            if name in strategy_map:
                params = strategy_config.get("params", {}).get(name, {})
                strategy = strategy_map[name](params)
                self.strategy_selector.register_strategy(strategy)
                logger.info(f"Registered strategy: {name}")

    async def run(
        self,
        symbol: str,
        exchange: str,
        start_date: datetime,
        end_date: datetime,
        timeframe: str = "1h",
    ) -> Dict[str, Any]:
        """Run backtest for a given symbol and date range."""
        logger.info(
            f"Starting backtest: {symbol} on {exchange} "
            f"from {start_date.date()} to {end_date.date()}"
        )

        # Fetch historical data
        connector = BinanceConnector(testnet=False)
        await connector.connect()

        all_ohlcv = []
        current_start = start_date
        while current_start < end_date:
            chunk_end = min(current_start + timedelta(days=30), end_date)
            ohlcv = await connector.fetch_ohlcv(
                symbol=symbol,
                timeframe=timeframe,
                start_time=int(current_start.timestamp() * 1000),
                end_time=int(chunk_end.timestamp() * 1000),
                limit=1000,
            )
            all_ohlcv.extend(ohlcv)
            current_start = chunk_end

        await connector.disconnect()

        if not all_ohlcv:
            logger.error("No data fetched for backtest")
            return {"error": "No data available"}

        # Convert to DataFrame
        df = pd.DataFrame([o.to_dict() for o in all_ohlcv])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df.set_index("timestamp", inplace=True)
        df.sort_index(inplace=True)

        # Run simulation
        self.risk_governor.initialize(self.initial_capital)
        window_size = self.config.get("window_size", 200)

        for i in range(window_size, len(df)):
            window = df.iloc[: i + 1]
            current_price = df.iloc[i]["close"]

            # Compute features
            features = self.feature_engine.compute_features(window)

            # Update drift engine
            for strategy_name in self.strategy_selector.strategies:
                actual_return = window.iloc[-1]["close"] / window.iloc[-2]["close"] - 1
                self.drift_engine.update_expectations(
                    strategy=strategy_name,
                    expected_return=0.0,
                    realized_return=actual_return,
                )

            # Select strategies
            selected = self.strategy_selector.select_strategies(
                market_data=window,
                features=features,
            )

            # Compute position sizes
            positions = self.allocator.compute_position_sizes(
                weights=selected,
                signals=self.strategy_selector.current_signals,
            )

            # Risk check
            exposure = self.allocator.get_total_exposure()
            open_positions = {
                p.strategy: p.to_dict()
                for p in self.position_manager.get_open_positions()
            }
            risk_result = self.risk_governor.check(
                current_equity=self.capital,
                current_exposure=exposure,
                positions=open_positions,
            )

            if risk_result["halted"]:
                logger.warning(f"Trading halted at {df.index[i]}: {risk_result['reason']}")
                continue

            # Execute trades
            for pos in positions:
                if pos["size"] > 0:
                    self.position_manager.open_position(
                        strategy=pos["strategy"],
                        symbol=symbol,
                        entry_price=current_price,
                        size=pos["size"],
                        entry_time=int(df.index[i].timestamp()),
                        direction=pos.get("direction", 1),
                    )

            # Update positions with current price
            self.position_manager.update_prices({symbol: current_price})

            # Track equity
            self.equity_curve.append(self.capital)
            self.timestamps.append(int(df.index[i].timestamp()))

        # Compute results
        results = self._compute_results(df)
        logger.info(f"Backtest completed: Sharpe={results['sharpe_ratio']:.2f}, "
                    f"Return={results['total_return_pct']:.2f}%")
        return results

    def _compute_results(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Compute backtest performance metrics."""
        equity = pd.Series(self.equity_curve, index=pd.to_datetime(self.timestamps, unit="s"))
        returns = equity.pct_change().dropna()

        total_return = (equity.iloc[-1] - self.initial_capital) / self.initial_capital * 100
        sharpe = returns.mean() / returns.std() * (365 * 24) ** 0.5 if returns.std() > 0 else 0.0

        # Max drawdown
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_dd = drawdown.min() * 100

        # Win rate
        winning_trades = sum(1 for t in self.trades if t.get("pnl", 0) > 0)
        win_rate = winning_trades / len(self.trades) * 100 if self.trades else 0.0

        return {
            "total_return_pct": float(total_return),
            "sharpe_ratio": float(sharpe),
            "max_drawdown_pct": float(max_dd),
            "win_rate_pct": float(win_rate),
            "total_trades": len(self.trades),
            "final_equity": float(equity.iloc[-1]),
            "volatility_pct": float(returns.std() * 100),
            "calmar_ratio": float(abs(total_return / max_dd)) if max_dd != 0 else 0.0,
        }


def parse_args():
    parser = argparse.ArgumentParser(description="Quantitative Trading Backtest Engine")
    parser.add_argument("--config", type=str, help="Path to backtest config YAML")
    parser.add_argument("--symbol", type=str, default="BTCUSDT", help="Trading symbol")
    parser.add_argument("--exchange", type=str, default="binance", help="Exchange name")
    parser.add_argument("--start", type=str, required=True, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, help="End date (YYYY-MM-DD)")
    parser.add_argument("--days", type=int, default=90, help="Number of days if no end date")
    parser.add_argument("--timeframe", type=str, default="1h", help="OHLCV timeframe")
    parser.add_argument("--capital", type=float, default=100_000.0, help="Initial capital")
    parser.add_argument("--output", type=str, help="Output file for results (JSON)")
    parser.add_argument("--optimize", action="store_true", help="Run parameter optimization")
    parser.add_argument("--strategy", type=str, help="Single strategy to backtest")
    parser.add_argument("--param-grid", type=str, help="JSON parameter grid for optimization")
    return parser.parse_args()


async def main():
    args = parse_args()

    # Load config
    config = {"initial_capital": args.capital}
    if args.config:
        with open(args.config, "r") as f:
            config.update(yaml.safe_load(f))

    # Parse dates
    start_date = datetime.strptime(args.start, "%Y-%m-%d")
    if args.end:
        end_date = datetime.strptime(args.end, "%Y-%m-%d")
    else:
        end_date = start_date + timedelta(days=args.days)

    # Run backtest
    engine = BacktestEngine(config)
    results = await engine.run(
        symbol=args.symbol,
        exchange=args.exchange,
        start_date=start_date,
        end_date=end_date,
        timeframe=args.timeframe,
    )

    # Output results
    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"Results saved to {args.output}")
    else:
        print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    asyncio.run(main())
