#!/usr/bin/env python3
"""
Paper Trading Script
====================
Runs the trading system in paper trading mode (simulated execution).
Allows testing the full pipeline without real capital at risk.

Each user gets $1,000 USDT of paper money to test the system in live
market conditions before committing real capital.

Usage:
    python scripts/paper_trade.py --config config/paper_trade.yaml
    python scripts/paper_trade.py --symbols BTCUSDT,ETHUSDT --capital 1000
    python scripts/paper_trade.py --duration 24h --interval 1m
"""

import argparse
import asyncio
import json
import logging
import signal
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.ingestion.binance_connector import BinanceConnector
from src.data.quality.data_gate import DataQualityGate
from src.data.features.feature_engine import FeatureEngine
from src.data.storage.timeseries_db import TimeSeriesDB
from src.regime.bayesian_gmm import BayesianGMM
from src.regime.structural_breaks import StructuralBreakDetector
from src.regime.regime_classifier import RegimeClassifier
from src.expectation.drift_engine import DriftEngine
from src.expectation.crowding_detector import CrowdingDetector
from src.expectation.significance_tester import SignificanceTester
from src.strategies.momentum import MomentumStrategy
from src.strategies.mean_reversion import MeanReversionStrategy
from src.strategies.liquidation import LiquidationStrategy
from src.strategies.basis_carry import BasisCarryStrategy
from src.strategies.gamma_scalping import GammaScalpingStrategy
from src.strategies.cash import CashStrategy
from src.strategies.grid import GridStrategy
from src.strategies.arbitrage import ArbitrageStrategy
from src.strategies.scalping import ScalpingStrategy
from src.strategies.swing import SwingStrategy
from src.selection.strategy_selector import StrategySelector
from src.selection.rotation_engine import RotationEngine
from src.portfolio.allocator import UncertaintyAwareAllocator
from src.portfolio.risk_governor import RiskGovernor
from src.portfolio.risk_engine import RiskEngine
from src.portfolio.position_manager import PositionManager
from src.execution.slippage_model import SlippageModel
from src.governance.kill_switch import KillSwitch
from src.governance.meta_drift import MetaDriftMonitor
from src.monitoring.structured_logger import StructuredLogger
from src.monitoring.alert_manager import AlertManager, AlertSeverity
from src.monitoring.metrics_collector import MetricsCollector
from src.monitoring.health_check import HealthCheck
from src.security.audit_logger import AuditLogger

logger = StructuredLogger().get_logger("paper_trade", "scripts")

# Global flag for graceful shutdown
running = True


def signal_handler(sig, frame):
    global running
    logger.info("Shutdown signal received, stopping paper trade...")
    running = False


class PaperTradeEngine:
    """Paper trading engine that simulates the full trading pipeline."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.capital = config.get("initial_capital", 1000.0)  # Default $1,000 paper money
        self.initial_capital = self.capital
        self.start_time = time.time()

        # Initialize all components
        self.connector = BinanceConnector(config.get("exchange", {}))
        self.quality_gate = DataQualityGate(config.get("quality", {}))
        self.feature_engine = FeatureEngine(config.get("features", {}))
        self.timeseries_db = TimeSeriesDB(config.get("storage", {}))
        self.drift_engine = DriftEngine(config=config.get("drift", {}))
        self.crowding_detector = CrowdingDetector(config.get("crowding", {}))
        self.significance_tester = SignificanceTester(config.get("significance", {}))
        self.strategy_selector = StrategySelector(
            drift_engine=self.drift_engine,
            crowding_detector=self.crowding_detector,
            config=config.get("selection", {}),
        )
        self.rotation_engine = RotationEngine(config.get("rotation", {}))
        self.allocator = UncertaintyAwareAllocator(config=config.get("allocator", {}))
        self.risk_governor = RiskGovernor(config.get("risk", {}))
        self.risk_engine = RiskEngine(config.get("risk_engine", {}))
        self.position_manager = PositionManager()
        self.slippage_model = SlippageModel(config.get("slippage", {}))
        self.kill_switch = KillSwitch(config.get("kill_switch", {}))
        self.meta_drift = MetaDriftMonitor(config.get("meta_drift", {}))
        self.alert_manager = AlertManager(config.get("alerts", {}))
        self.metrics = MetricsCollector(config.get("metrics", {}))
        self.health_check = HealthCheck(config.get("health", {}))
        self.audit_logger = AuditLogger(config=config.get("audit", {}))

        # Register strategies
        self._register_strategies()

        # Market data buffers
        self.market_data: Dict[str, pd.DataFrame] = {}
        self.feature_cache: Dict[str, pd.DataFrame] = {}

        # Tracked symbols
        self.symbols: List[str] = []

        # Performance tracking
        self.equity_curve: List[float] = []
        self.trades: List[Dict[str, Any]] = []

    def _register_strategies(self):
        """Register all trading strategies (all 10 for paper trading)."""
        strategies = [
            MomentumStrategy(),
            MeanReversionStrategy(),
            LiquidationStrategy(),
            BasisCarryStrategy(),
            GammaScalpingStrategy(),
            CashStrategy(),
            GridStrategy(),
            ArbitrageStrategy(),
            ScalpingStrategy(),
            SwingStrategy(),
        ]
        for s in strategies:
            self.strategy_selector.register_strategy(s)
        logger.info(f"Registered {len(strategies)} strategies for paper trading")

    async def initialize(self, symbols: List[str]):
        """Initialize connections and load initial data."""
        self.symbols = symbols
        logger.info(f"Initializing paper trade with symbols: {symbols}")

        # Connect to exchange
        await self.connector.connect()
        logger.info("Connected to exchange")

        # Initialize risk governor
        self.risk_governor.initialize(self.capital)

        # Load initial market data
        for symbol in symbols:
            ohlcv = await self.connector.fetch_ohlcv(
                symbol=symbol,
                timeframe="1h",
                limit=500,
            )
            if ohlcv:
                df = pd.DataFrame([o.to_dict() for o in ohlcv])
                df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
                df.set_index("timestamp", inplace=True)
                df.sort_index(inplace=True)
                self.market_data[symbol] = df

                # Compute initial features
                features = self.feature_engine.compute_features(df)
                if features is not None:
                    self.feature_cache[symbol] = features

                logger.info(f"Loaded {len(df)} candles for {symbol}")

        logger.info("Initialization complete")

    async def run_tick(self):
        """Execute one trading tick - the core loop iteration."""
        for symbol in self.symbols:
            try:
                await self._process_symbol(symbol)
            except Exception as e:
                logger.error(f"Error processing {symbol}: {e}")

    async def _process_symbol(self, symbol: str):
        """Process a single symbol through the trading pipeline."""
        # 1. Fetch latest data
        ohlcv = await self.connector.fetch_ohlcv(
            symbol=symbol,
            timeframe="1h",
            limit=2,
        )
        if not ohlcv:
            return

        latest = ohlcv[-1]
        current_price = latest.close

        # 2. Quality check
        quality = self.quality_gate.validate_ohlcv(latest)
        if not quality.passed:
            logger.warning(f"Data quality check failed for {symbol}: {quality.reason}")
            return

        # 3. Update market data buffer
        new_row = pd.DataFrame([latest.to_dict()])
        new_row["timestamp"] = pd.to_datetime(new_row["timestamp"], unit="ms")
        new_row.set_index("timestamp", inplace=True)

        if symbol in self.market_data:
            self.market_data[symbol] = pd.concat([self.market_data[symbol], new_row])
            # Keep last 1000 candles
            self.market_data[symbol] = self.market_data[symbol].iloc[-1000:]
        else:
            self.market_data[symbol] = new_row

        df = self.market_data[symbol]

        # 4. Compute features
        features = self.feature_engine.compute_features(df)
        if features is None or features.empty:
            return
        self.feature_cache[symbol] = features

        # 5. Update drift engine
        if len(df) > 1:
            actual_return = df.iloc[-1]["close"] / df.iloc[-2]["close"] - 1
            for strategy_name in self.strategy_selector.strategy_names:
                self.drift_engine.update_expectations(
                    strategy=strategy_name,
                    expected_return=0.0,  # No conditional model in paper trade mode
                    realized_return=actual_return,
                )

        # 6. Select strategies
        selected = self.strategy_selector.select_strategies(
            market_data=df,
            features=features,
            regime_probs=None,
        )

        # Debug: check what select_strategies returned
        for k, v in selected.items():
            if not isinstance(v, (int, float)):
                logger.error(f"select_strategies returned non-numeric weight for '{k}': type={type(v).__name__}, value={v}")
                logger.error(f"Full selected dict: {selected}")

        # 7. Compute position sizes
        positions = self.allocator.compute_position_sizes(
            weights=selected,
            signals=self.strategy_selector.current_signals,
        )

        # 8. Risk check
        exposure = self.allocator.get_total_exposure()
        open_positions = {
            p.strategy: p.to_dict() for p in self.position_manager.get_open_positions()
        }
        risk_result = self.risk_governor.check(
            current_equity=self.capital,
            current_exposure=exposure,
            positions=open_positions,
        )

        if risk_result["trading_halted"]:
            logger.warning(f"Risk halt triggered: {risk_result.get('halt_reason', 'Unknown')}")
            self.alert_manager.send_alert(
                severity=AlertSeverity.CRITICAL,
                title="Risk Halt Triggered",
                message=risk_result.get("halt_reason", "Unknown"),
                source="paper_trade",
            )
            return

        # 9. Execute trades (simulated)
        for pos in positions.values():
            if pos["size_abs"] > 0:
                # Simulate slippage
                slippage = self.slippage_model.estimate_slippage(
                    symbol=symbol,
                    side="buy" if pos.get("direction", 1) > 0 else "sell",
                    order_value=pos["size_abs"] * current_price,
                    volume=pos["size_abs"],
                    avg_daily_volume=pos["size_abs"] * 100,  # rough estimate
                    spread_bps=5.0,  # default spread
                    urgency="normal",
                )
                exec_price = current_price * (1 + slippage["total_slippage_bps"] / 10000)

                self.position_manager.open_position(
                    strategy=pos["strategy"],
                    symbol=symbol,
                    direction=pos.get("direction", 1),
                    quantity=pos["size_abs"],
                    entry_price=exec_price,
                    entry_time=int(time.time() * 1000),
                )

                self.trades.append({
                    "timestamp": time.time(),
                    "symbol": symbol,
                    "strategy": pos["strategy"],
                    "side": "buy",
                    "price": exec_price,
                    "size": pos["size_abs"],
                    "slippage_bps": slippage["total_slippage_bps"],
                })

        # 10. Update positions
        self.position_manager.update_prices({symbol: current_price})

        # 11. Track metrics
        self.capital = self.initial_capital + self.position_manager.get_total_unrealized_pnl()
        self.equity_curve.append(self.capital)

        # 12. Update metrics
        self.metrics.set_gauge("portfolio_value", self.capital)
        self.metrics.set_gauge("exposure", exposure)
        self.metrics.increment_counter("ticks_processed")

    async def run(self, duration_seconds: int = 3600, interval_seconds: int = 60):
        """Run the paper trading loop."""
        global running
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

        end_time = time.time() + duration_seconds
        tick_count = 0

        logger.info(f"Starting paper trade loop for {duration_seconds}s (interval: {interval_seconds}s)")

        while running and time.time() < end_time:
            tick_start = time.time()
            tick_count += 1

            try:
                await self.run_tick()
            except Exception as e:
                logger.error(f"Tick error: {e}")

            # Print status every 10 ticks
            if tick_count % 10 == 0:
                pnl = (self.capital - self.initial_capital) / self.initial_capital * 100
                logger.info(
                    f"[Tick {tick_count}] Equity: ${self.capital:,.2f} "
                    f"({pnl:+.2f}%) | "
                    f"Positions: {len(self.position_manager.get_open_positions_dict())} | "
                    f"Exposure: {self.allocator.get_total_exposure():.1%}"
                )

            # Sleep for remaining interval
            elapsed = time.time() - tick_start
            sleep_time = max(0, interval_seconds - elapsed)
            if sleep_time > 0:
                await asyncio.sleep(sleep_time)

        # Shutdown
        logger.info(f"Paper trade completed. Final equity: ${self.capital:,.2f}")
        pnl = (self.capital - self.initial_capital) / self.initial_capital * 100
        logger.info(f"Total P&L: {pnl:+.2f}% over {tick_count} ticks")

        await self.connector.disconnect()


def parse_args():
    parser = argparse.ArgumentParser(description="Paper Trading Engine")
    parser.add_argument("--config", type=str, help="Path to config YAML")
    parser.add_argument("--symbols", type=str, default="BTCUSDT,ETHUSDT",
                       help="Comma-separated symbols")
    parser.add_argument("--capital", type=float, default=1000.0,
                       help="Initial paper capital (default: $1,000)")
    parser.add_argument("--duration", type=str, default="24h",
                       help="Duration (e.g., 1h, 24h, 7d)")
    parser.add_argument("--interval", type=int, default=60,
                       help="Tick interval in seconds")
    return parser.parse_args()


def parse_duration(duration_str: str) -> int:
    unit = duration_str[-1]
    value = int(duration_str[:-1])
    multipliers = {"h": 3600, "d": 86400, "m": 60, "s": 1}
    return value * multipliers.get(unit, 3600)


async def main():
    args = parse_args()

    config = {"initial_capital": args.capital}
    if args.config:
        with open(args.config, "r") as f:
            config.update(yaml.safe_load(f))

    symbols = [s.strip() for s in args.symbols.split(",")]
    duration = parse_duration(args.duration)

    engine = PaperTradeEngine(config)
    await engine.initialize(symbols)
    await engine.run(duration_seconds=duration, interval_seconds=args.interval)


if __name__ == "__main__":
    asyncio.run(main())
