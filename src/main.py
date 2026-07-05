"""
Application entry point for the quantitative trading system.
Orchestrates all components: data ingestion, regime detection, EDM,
strategy selection, portfolio management, execution, and monitoring.
"""
from __future__ import annotations

import os
import sys
import asyncio
import signal
from typing import Any, Dict, List, Optional, Set
from datetime import datetime

import pandas as pd
from dotenv import load_dotenv

# Ensure src is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Load .env file before any config is read so API keys are available
load_dotenv()

from src.utils.config_loader import ConfigLoader
from src.monitoring.structured_logger import StructuredLogger
from src.data.ingestion.binance_connector import BinanceConnector
from src.data.ingestion.okx_connector import OKXConnector
from src.data.ingestion.coinbase_connector import CoinbaseConnector
from src.data.ingestion.coingecko_connector import CoinGeckoConnector
from src.data.ingestion.freqtrade_connector import FreqtradeConnector
from src.data.ingestion.base_connector import OHLCV
from src.data.quality.data_gate import DataQualityGate
from src.data.quality.outlier_detector import OutlierDetector
from src.data.features.feature_engine import FeatureEngine
from src.data.features.feature_store import FeatureStoreManager, FeatureViewDefinition, FeatureServiceDefinition
from src.data.storage.timeseries_db import TimeSeriesDB
from src.data.storage.object_store import ObjectStore
from src.regime.bayesian_gmm import BayesianGMM
from src.regime.regime_classifier import RegimeClassifier
from src.regime.structural_breaks import StructuralBreakDetector
from src.strategies.momentum import MomentumStrategy
from src.strategies.mean_reversion import MeanReversionStrategy
from src.strategies.liquidation import LiquidationStrategy
from src.strategies.basis_carry import BasisCarryStrategy
from src.strategies.cash import CashStrategy
from src.strategies.gamma_scalping import GammaScalpingStrategy
from src.strategies.base_strategy import Signal
from src.expectation.drift_engine import DriftEngine
from src.expectation.conditional_model import ConditionalExpectationModel
from src.expectation.crowding_detector import CrowdingDetector
from src.expectation.significance_tester import SignificanceTester
from src.selection.strategy_selector import StrategySelector
from src.selection.rotation_engine import RotationEngine
from src.portfolio.risk_governor import RiskGovernor
from src.portfolio.risk_engine import RiskEngine
from src.portfolio.allocator import UncertaintyAwareAllocator
from src.portfolio.position_manager import PositionManager
from src.execution.exchange_client import ExchangeClient
from src.execution.order_manager import OrderManager, OrderRequest
from src.execution.slippage_model import SlippageModel
from src.governance.kill_switch import KillSwitch
from src.governance.meta_drift import MetaDriftMonitor
from src.governance.model_registry import ModelRegistry
from src.security.key_manager import KeyManager
from src.security.audit_logger import AuditLogger
from src.security.disaster_recovery import DisasterRecovery
from src.security.reconciliation import ReconciliationEngine
from src.monitoring.health_check import HealthCheck
from src.monitoring.alert_manager import AlertManager, AlertSeverity
from src.monitoring.metrics_collector import MetricsCollector

logger = StructuredLogger().get_logger(__name__)


class TradingSystem:
    """
    Main trading system orchestrator.
    Manages lifecycle, component coordination, and graceful shutdown.
    """

    def __init__(self, config_path: Optional[str] = None):
        self._config_loader = ConfigLoader()
        self._config = self._config_loader.load()
        self._running = False
        self._shutdown_event = asyncio.Event()
        self._components: Dict[str, Any] = {}
        self._tasks: List[asyncio.Task] = []
        self._start_time: Optional[datetime] = None
        self._symbols: List[str] = self._config.get("data", {}).get("symbols", ["BTC/USDT"])
        self._timeframe: str = self._config.get("data", {}).get("primary_timeframe", "5m")
        self._initial_capital: float = self._config.get("portfolio", {}).get("initial_capital", 10000.0)

        # Register signal handlers using loop.add_signal_handler (safe for asyncio)
        # Fallback to signal.signal for Windows compatibility
        self._signal_registered = False

    async def initialize(self) -> bool:
        """Initialize all system components."""
        logger.info("Initializing trading system...")

        try:
            # Layer 0: Governance & Security (Initialized first for KeyManager)
            await self._init_governance()

            # Layer 1: Data Pipeline
            await self._init_data_pipeline()

            # Layer 2: Regime Detection
            await self._init_regime_detection()

            # Layer 3: Expectation Determination (EDM)
            await self._init_edm()

            # Layer 4: Strategy Selection
            await self._init_strategy_selection()

            # Layer 5: Portfolio & Risk Management
            await self._init_portfolio_risk()

            # Layer 6: Execution
            await self._init_execution()

            # Layer 7: Monitoring
            await self._init_monitoring()

            # Register all components with health check
            self._register_health_checks()

            # Register signal handlers after event loop is running
            self._register_signal_handlers()

            self._start_time = datetime.now()
            logger.info("Trading system initialized successfully",
                        extra={"components": list(self._components.keys())})
            return True

        except Exception as e:
            logger.error("System initialization failed", extra={"error": f"{type(e).__name__}: {e}"})
            import traceback
            traceback.print_exc()
            await self.shutdown()
            return False

    def _register_signal_handlers(self):
        """Register signal handlers safely for asyncio."""
        try:
            loop = asyncio.get_running_loop()
            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    loop.add_signal_handler(sig, lambda s=sig: self._signal_handler(s, None))
                except NotImplementedError:
                    # Windows doesn't support add_signal_handler
                    signal.signal(sig, lambda s, f: self._signal_handler(s, f))
            self._signal_registered = True
        except RuntimeError:
            # No running loop yet, use traditional signal
            signal.signal(signal.SIGINT, lambda s, f: self._signal_handler(s, f))
            signal.signal(signal.SIGTERM, lambda s, f: self._signal_handler(s, f))

    async def _init_data_pipeline(self):
        """Initialize data ingestion, quality, features, and storage."""
        exchange_config = self._config.get("data", {}).get("ingestion", {}).get("exchanges", {})
        key_manager = self._components.get("key_manager")

        # Exchange connectors
        if exchange_config.get("binance", {}).get("enabled", True):
            keys = {}
            if key_manager:
                try:
                    keys = key_manager.get_keys("binance")
                except Exception:
                    logger.warning("Could not load keys for Binance ingestion")

            self._components["binance"] = BinanceConnector(
                api_key=keys.get("api_key", ""),
                api_secret=keys.get("api_secret", ""),
                config=exchange_config.get("binance", {})
            )

        if exchange_config.get("okx", {}).get("enabled", False):
            keys = {}
            if key_manager:
                try:
                    keys = key_manager.get_keys("okx")
                except Exception:
                    logger.warning("Could not load keys for OKX ingestion")

            self._components["okx"] = OKXConnector(
                api_key=keys.get("api_key", ""),
                api_secret=keys.get("api_secret", ""),
                config=exchange_config.get("okx", {})
            )

        if exchange_config.get("coinbase", {}).get("enabled", False):
            keys = {}
            if key_manager:
                try:
                    keys = key_manager.get_keys("coinbase")
                except Exception:
                    logger.warning("Could not load keys for Coinbase ingestion")

            self._components["coinbase"] = CoinbaseConnector(
                api_key=keys.get("api_key", ""),
                api_secret=keys.get("api_secret", ""),
                config=exchange_config.get("coinbase", {})
            )

        # CoinGecko — market data aggregator (no API key needed for free tier)
        if exchange_config.get("coingecko", {}).get("enabled", True):
            self._components["coingecko"] = CoinGeckoConnector(
                config=exchange_config.get("coingecko", {})
            )

        # Freqtrade — bridge to running Freqtrade instance
        if exchange_config.get("freqtrade", {}).get("enabled", False):
            keys = {}
            if key_manager:
                try:
                    keys = key_manager.get_keys("freqtrade")
                except Exception:
                    logger.warning("Could not load keys for Freqtrade")

            self._components["freqtrade"] = FreqtradeConnector(
                api_key=keys.get("api_key", ""),
                config=exchange_config.get("freqtrade", {})
            )

        # Data quality
        self._components["data_gate"] = DataQualityGate(self._config.get("data", {}).get("quality", {}))
        self._components["outlier_detector"] = OutlierDetector(self._config.get("data", {}).get("outlier_detection", {}))

        # Feature engineering
        self._components["feature_engine"] = FeatureEngine(self._config.get("data", {}).get("features", {}))

        # Feature store
        feature_store = FeatureStoreManager(self._config.get("feature_store", {}))
        await feature_store.initialize()
        self._register_default_feature_views(feature_store)
        self._components["feature_store"] = feature_store

        # Storage
        self._components["timeseries_db"] = TimeSeriesDB(config=self._config.get("data", {}).get("storage", {}))
        object_store = ObjectStore(self._config.get("object_store", {}))
        await object_store.initialize()
        self._components["object_store"] = object_store

    async def _init_regime_detection(self):
        """Initialize regime classification components."""
        self._components["regime_classifier"] = RegimeClassifier(self._config.get("regime", {}))
        self._components["structural_breaks"] = StructuralBreakDetector(
            config=self._config.get("regime", {}).get("structural_break", {})
        )

    async def _init_edm(self):
        """Initialize Expectation Determination Model components."""
        self._components["drift_engine"] = DriftEngine(config=self._config.get("edm", {}))
        self._components["conditional_model"] = ConditionalExpectationModel(
            strategy_name="ensemble",
            config=self._config.get("edm", {}).get("conditional_model", {})
        )
        self._components["crowding_detector"] = CrowdingDetector(
            config=self._config.get("edm", {}).get("crowding", {})
        )
        self._components["significance_tester"] = SignificanceTester(
            self._config.get("significance", {})
        )

    async def _init_strategy_selection(self):
        """Initialize strategy selection and rotation."""
        drift_engine = self._components.get("drift_engine")
        crowding_detector = self._components.get("crowding_detector")
        selector = StrategySelector(
            drift_engine=drift_engine,
            crowding_detector=crowding_detector,
            config=self._config.get("edm", {}).get("rotation", {}),
        )

        # Register all strategies
        strategies = {
            "momentum": MomentumStrategy(self._config.get("strategies", {}).get("momentum", {})),
            "mean_reversion": MeanReversionStrategy(self._config.get("strategies", {}).get("mean_reversion", {})),
            "liquidation": LiquidationStrategy(self._config.get("strategies", {}).get("liquidation", {})),
            "basis_carry": BasisCarryStrategy(self._config.get("strategies", {}).get("basis_carry", {})),
            "cash": CashStrategy(self._config.get("strategies", {}).get("cash", {})),
            "gamma_scalping": GammaScalpingStrategy(self._config.get("strategies", {}).get("gamma_scalping", {})),
        }

        for name, strategy in strategies.items():
            if self._config.get("strategies", {}).get(name, {}).get("enabled", True):
                selector.register_strategy(strategy)
                logger.info(f"Registered strategy: {name}")

        self._components["strategy_selector"] = selector
        self._components["rotation_engine"] = RotationEngine(self._config.get("rotation", {}))

    async def _init_portfolio_risk(self):
        """Initialize portfolio and risk management."""
        self._components["risk_governor"] = RiskGovernor(self._config.get("portfolio", {}).get("risk", {}))
        self._components["risk_engine"] = RiskEngine(self._config.get("risk_engine", {}))
        self._components["allocator"] = UncertaintyAwareAllocator(
            config=self._config.get("portfolio", {}).get("allocation", {})
        )
        self._components["position_manager"] = PositionManager()

        # Initialize risk governor with initial capital
        self._components["risk_governor"].initialize(self._initial_capital)

    async def _init_execution(self):
        """Initialize execution components."""
        execution_config = self._config.get("execution", {})
        key_manager = self._components.get("key_manager")

        # Initialize order manager first (it will hold the exchange clients)
        order_manager = OrderManager(
            config=execution_config,
            position_manager=self._components["position_manager"],
            risk_governor=self._components["risk_governor"],
            slippage_model=SlippageModel(execution_config.get("slippage", {})),
        )
        self._components["order_manager"] = order_manager

        # Initialize exchange clients for enabled exchanges
        exchange_config = self._config.get("data", {}).get("ingestion", {}).get("exchanges", {})

        # Determine which exchanges to enable for execution
        # For now, we enable binance as the primary
        exchanges_to_init = ["binance"]
        if exchange_config.get("okx", {}).get("enabled"):
            exchanges_to_init.append("okx")
        if exchange_config.get("coinbase", {}).get("enabled"):
            exchanges_to_init.append("coinbase")

        for ex_id in exchanges_to_init:
            keys = {}
            if key_manager:
                try:
                    keys = key_manager.get_keys(ex_id)
                except Exception as e:
                    logger.warning(f"Could not load keys for {ex_id} execution: {e}")

            try:
                client = ExchangeClient(
                    exchange_id=ex_id,
                    config=execution_config,
                    api_key=keys.get("api_key"),
                    api_secret=keys.get("api_secret"),
                    passphrase=keys.get("passphrase"),
                )
                order_manager.register_exchange_client(ex_id, client)
                # Keep a reference to the primary client
                if ex_id == "binance":
                    self._components["exchange_client"] = client
                logger.info(f"Initialized exchange client for {ex_id}")
            except Exception as e:
                logger.error(f"Failed to initialize exchange client for {ex_id}: {e}")

        self._components["slippage_model"] = order_manager._slippage_model

    async def _init_governance(self):
        """Initialize governance and security components."""
        self._components["kill_switch"] = KillSwitch(self._config.get("governance", {}).get("kill_switch", {}))
        self._components["meta_drift"] = MetaDriftMonitor(self._config.get("governance", {}).get("meta_drift", {}))
        self._components["model_registry"] = ModelRegistry(self._config.get("governance", {}).get("model_registry", {}))
        self._components["key_manager"] = KeyManager(self._config.get("security", {}).get("key_management", {}))
        self._components["audit_logger"] = AuditLogger(config=self._config.get("security", {}).get("audit", {}))
        self._components["disaster_recovery"] = DisasterRecovery(self._config.get("security", {}).get("disaster_recovery", {}))
        self._components["reconciliation"] = ReconciliationEngine(self._config.get("security", {}).get("reconciliation", {}))

        # Register initial models in the model registry so they are active
        model_registry = self._components["model_registry"]
        try:
            # Register regime detection model
            model_registry.register_model(
                model_type="bayesian_gmm",
                purpose="regime_detection",
                parameters={"n_components": 4, "covariance_type": "full", "max_iter": 100},
                features_used=["returns", "volatility", "volume_imbalance", "spread"],
                notes="Bayesian GMM for market regime classification",
            )
            # Register ensemble prediction model
            model_registry.register_model(
                model_type="ensemble",
                purpose="price_prediction",
                parameters={"n_estimators": 100, "learning_rate": 0.05, "max_depth": 6},
                features_used=["price_features", "volume_features", "technical_features", "microstructure_features"],
                notes="Ensemble model for price direction prediction",
            )
            # Register risk model
            model_registry.register_model(
                model_type="risk_model",
                purpose="risk_assessment",
                parameters={"var_confidence": 0.95, "covariance_lookback": 252},
                features_used=["returns", "positions", "correlation_matrix"],
                notes="Value-at-Risk and portfolio risk assessment model",
            )
            logger.info("Registered %d initial models in ModelRegistry", 3)
        except Exception as e:
            logger.warning("Failed to register initial models: %s", str(e))

    async def _init_monitoring(self):
        """Initialize monitoring components."""
        self._components["health_check"] = HealthCheck(self._config.get("monitoring", {}))
        self._components["alert_manager"] = AlertManager(self._config.get("monitoring", {}).get("alerting", {}))
        self._components["metrics_collector"] = MetricsCollector(self._config.get("monitoring", {}))

    def _register_default_feature_views(self, feature_store: FeatureStoreManager):
        """Register default feature views for the trading system."""
        feature_store.register_feature_view(FeatureViewDefinition(
            name="market_features",
            entities=["symbol"],
            features=["price_features", "volume_features", "technical_features", "microstructure_features"],
            description="Market data features for trading signals",
        ))
        feature_store.register_feature_view(FeatureViewDefinition(
            name="regime_features",
            entities=["symbol", "timestamp"],
            features=["regime_probabilities", "volatility_regime", "trend_regime"],
            description="Regime detection features",
        ))
        feature_store.register_feature_service(FeatureServiceDefinition(
            name="trading_service",
            feature_views=["market_features", "regime_features"],
            description="Complete feature set for trading decisions",
        ))

    def _register_health_checks(self):
        """Register all components with the health check system."""
        health = self._components["health_check"]

        for name, component in self._components.items():
            if hasattr(component, 'get_status'):
                health.register_check(
                    component_id=name,
                    check_fn=lambda c=component: c.get_status(),
                    interval_seconds=30,
                )

    async def start(self):
        """Start the trading system."""
        if self._running:
            logger.warning("System is already running")
            return

        initialized = await self.initialize()
        if not initialized:
            logger.error("Failed to initialize system")
            return

        self._running = True
        logger.info("Trading system started")

        # Start main loops
        self._tasks.append(asyncio.create_task(self._trading_loop()))
        self._tasks.append(asyncio.create_task(self._monitoring_loop()))
        self._tasks.append(asyncio.create_task(self._reconciliation_loop()))

        # Wait for shutdown signal
        await self._shutdown_event.wait()

        # Shutdown when event is set
        await self.shutdown()

    async def _trading_loop(self):
        """Main trading loop - process market data, generate signals, execute trades."""
        logger.info("Trading loop started")

        while self._running:
            try:
                # 1. Fetch market data for all symbols
                market_data = await self._fetch_market_data()
                if market_data.empty:
                    logger.warning("No market data received")
                    await asyncio.sleep(1)
                    continue

                # 2. Validate data quality
                quality_report = self._components["data_gate"].validate_ohlcv_dataframe(market_data)
                if not quality_report.passed:
                    logger.warning("Data quality check failed", extra=quality_report.to_dict())
                    await asyncio.sleep(1)
                    continue

                # 3. Compute features
                features = self._components["feature_engine"].compute_features(market_data)

                # 4. Classify regime
                regime_result = self._components["regime_classifier"].classify(features)
                regime_type = regime_result.regime.value if hasattr(regime_result, 'regime') else "unknown"

                # 5. Update EDM with actual returns
                latest_close = market_data["close"].iloc[-1] if "close" in market_data.columns else 0.0
                prev_close = market_data["close"].iloc[-2] if len(market_data) > 1 and "close" in market_data.columns else latest_close
                actual_return = (latest_close - prev_close) / max(prev_close, 1e-10)

                # 6. Select strategies
                selected_weights = self._components["strategy_selector"].select_strategies(
                    market_data=market_data,
                    features=features,
                    regime_probs=None,
                )

                if not selected_weights:
                    await asyncio.sleep(1)
                    continue

                # Update drift engine expectations for each strategy
                for strategy_name in selected_weights:
                    self._components["drift_engine"].update_expectations(
                        strategy=strategy_name,
                        expected_return=0.0,
                        realized_return=actual_return,
                    )

                # 7. Compute position sizes via allocator
                portfolio_value = self._get_portfolio_value()
                # Build signals dict from strategy selector's current signals
                strategy_signals = {}
                for name in selected_weights:
                    sig = self._components["strategy_selector"].current_signals.get(name)
                    if sig is not None:
                        strategy_signals[name] = sig
                positions = self._components["allocator"].compute_position_sizes(
                    weights=selected_weights,
                    signals=strategy_signals,
                )

                # 8. Check risk
                current_exposure = self._components["allocator"].get_total_exposure()
                risk_check = self._components["risk_governor"].check(
                    current_equity=portfolio_value,
                    current_exposure=current_exposure,
                    positions=self._components["position_manager"].get_open_positions(),
                )

                if risk_check.get("halted", False):
                    logger.warning("Trading halted by risk governor",
                                   extra={"reason": risk_check.get("reason", "unknown")})
                    await asyncio.sleep(5)
                    continue

                # 9. Execute trades for selected strategies
                for strategy_name, weight in selected_weights.items():
                    if weight <= 0:
                        continue
                    signal_info = self._components["strategy_selector"].current_signals.get(strategy_name)
                    if signal_info:
                        await self._execute_signal(strategy_name, signal_info, market_data, weight)

                # 10. Update rotation engine with performance
                vol = float(market_data["close"].pct_change().std()) if "close" in market_data.columns else 0.0
                score = actual_return / max(vol, 1e-10) if vol > 0 else 0.0
                self._components["rotation_engine"].update_strategy_performance(
                    strategy="all",
                    return_value=actual_return,
                    score=score,
                )

                # 11. Update metrics
                self._components["metrics_collector"].set_gauge(
                    "portfolio_value", portfolio_value
                )
                self._components["metrics_collector"].set_gauge(
                    "current_exposure", current_exposure
                )
                self._components["metrics_collector"].increment_counter(
                    "trading_loop_iterations", 1.0
                )

                await asyncio.sleep(1)  # Trading interval

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Trading loop error: {e}")
                await asyncio.sleep(5)

    async def _monitoring_loop(self):
        """Periodic monitoring and health checks."""
        while self._running:
            try:
                # Run health checks
                health_status = await self._components["health_check"].run_all_checks()

                # Update metrics
                self._components["metrics_collector"].update_system_metrics()

                # Check for unhealthy components
                if not health_status.get("healthy", True):
                    unhealthy = health_status.get("unhealthy_components", [])
                    for component in unhealthy:
                        self._components["alert_manager"].send_alert(
                            severity=AlertSeverity.HIGH,
                            source="health_check",
                            title=f"Unhealthy component: {component}",
                            message=f"Component {component} failed health check",
                        )

                await asyncio.sleep(30)  # Monitoring interval

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Monitoring loop error", extra={"error": str(e)})
                await asyncio.sleep(30)

    async def _reconciliation_loop(self):
        """Periodic trade and position reconciliation."""
        while self._running:
            try:
                # Reconcile orders
                order_result = await self._components["order_manager"].reconcile_orders()

                # Get exchange positions
                exchange_positions = []
                exchange_client = self._components.get("exchange_client")
                if exchange_client:
                    try:
                        exchange_positions = await exchange_client.get_positions()
                    except Exception as e:
                        logger.warning("Failed to fetch exchange positions", extra={"error": str(e)})

                # Get local positions
                local_positions = self._components["position_manager"].get_open_positions()

                # Reconcile positions — iterate over each position
                all_matched = True
                all_symbols = set()
                for pos in exchange_positions:
                    symbol = pos.get("symbol", pos.get("info", {}).get("symbol", "unknown"))
                    all_symbols.add(symbol)
                    position_result = await self._components["reconciliation"].reconcile_positions(
                        symbol=symbol,
                        exchange_position=pos,
                        internal_position=local_positions.get(symbol),
                    )
                    if not position_result.passed:
                        all_matched = False
                        logger.warning("Position reconciliation mismatch",
                                       extra=position_result.to_dict())

                # Also check local positions not on exchange
                for symbol in local_positions:
                    if symbol not in all_symbols:
                        position_result = await self._components["reconciliation"].reconcile_positions(
                            symbol=symbol,
                            exchange_position=None,
                            internal_position=local_positions[symbol],
                        )
                        if not position_result.passed:
                            all_matched = False
                            logger.warning("Position reconciliation mismatch (local only)",
                                           extra=position_result.to_dict())

                await asyncio.sleep(300)  # Every 5 minutes

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Reconciliation loop error: {e}")
                await asyncio.sleep(300)

    async def _fetch_market_data(self) -> pd.DataFrame:
        """
        Fetch current market data from exchange.
        Returns a DataFrame with OHLCV data for all tracked symbols.
        """
        # Try to find an active connector
        connector = self._components.get("binance") or self._components.get("okx") or self._components.get("coinbase")
        if not connector:
            logger.warning("No exchange connector available")
            return pd.DataFrame()

        try:
            # Ensure connected
            if not connector._connected:
                await connector.connect()

            all_ohlcvs = []
            for symbol in self._symbols:
                ohlcvs = await connector.fetch_ohlcv(
                    symbol=symbol,
                    timeframe=self._timeframe,
                    limit=200,  # Enough for feature computation
                )
                for ohlcv in ohlcvs:
                    all_ohlcvs.append({
                        "timestamp": pd.to_datetime(ohlcv.timestamp, unit="ms"),
                        "symbol": ohlcv.symbol,
                        "open": ohlcv.open,
                        "high": ohlcv.high,
                        "low": ohlcv.low,
                        "close": ohlcv.close,
                        "volume": ohlcv.volume,
                        "exchange": ohlcv.exchange,
                    })

            if not all_ohlcvs:
                return pd.DataFrame()

            df = pd.DataFrame(all_ohlcvs)
            df.set_index("timestamp", inplace=True)
            df.sort_index(inplace=True)

            # Store in time-series DB
            await self._components["timeseries_db"].write_ohlcv(
                df=df,
                symbol=",".join(self._symbols),
                exchange=connector.exchange_id if hasattr(connector, 'exchange_id') else "unknown",
            )

            return df

        except Exception as e:
            logger.error(f"Failed to fetch market data: {e}")
            return pd.DataFrame()

    async def _execute_signal(
        self,
        strategy_name: str,
        signal_info: Signal,
        market_data: pd.DataFrame,
        weight: float,
    ):
        """
        Execute a trading signal by submitting an order.
        """
        # Signal uses direction: -1 (short/sell), 0 (neutral/hold), 1 (long/buy)
        if not signal_info or signal_info.direction == 0 or signal_info.confidence < 0.1:
            return

        try:
            # Determine symbol from signal or use first tracked symbol
            symbol = signal_info.symbol if hasattr(signal_info, 'symbol') and signal_info.symbol else self._symbols[0]

            # Get current price
            current_price = market_data["close"].iloc[-1] if "close" in market_data.columns else 0.0
            if current_price <= 0:
                logger.warning(f"Cannot execute {strategy_name}: no valid price")
                return

            # Calculate position size
            portfolio_value = self._get_portfolio_value()
            position_value = portfolio_value * weight * signal_info.confidence
            quantity = position_value / current_price

            # Round to appropriate precision
            exchange_client = self._components.get("exchange_client")
            if exchange_client:
                try:
                    precision = exchange_client.get_amount_precision(symbol)
                    quantity = round(quantity, precision)
                except Exception:
                    quantity = round(quantity, 6)

            if quantity <= 0:
                return

            # Map signal direction to order side
            if signal_info.direction > 0:
                side = "buy"
                action_label = "buy"
            else:
                side = "sell"
                action_label = "sell"

            # Determine best exchange or use SOR
            exchange_id = "binance"
            exec_algo = "twap"
            exec_params = {}

            # If multiple exchanges are available, use SOR
            order_manager = self._components.get("order_manager")
            if order_manager and len(order_manager._exchange_clients) > 1:
                exec_algo = "sor"
                # Prepare exchange info for SOR
                exchanges = []
                for ex_id, client in order_manager._exchange_clients.items():
                    # For now, use last price as heuristic
                    exchanges.append({
                        "name": ex_id,
                        "price": current_price,
                        "liquidity": 1000000.0, # Placeholder
                        "fee_bps": 10.0 if ex_id == "binance" else 8.0,
                        "latency_ms": 100.0,
                    })
                exec_params["exchanges"] = exchanges
                exec_params["routing_strategy"] = "balanced"

            # Submit order via order manager
            order_request = OrderRequest(
                strategy=strategy_name,
                symbol=symbol,
                side=side,
                quantity=quantity,
                order_type="limit",
                price=current_price,
                exchange=exchange_id,
                execution_algorithm=exec_algo,
                execution_params=exec_params,
                metadata={
                    "signal_action": action_label,
                    "signal_direction": signal_info.direction,
                    "signal_confidence": signal_info.confidence,
                    "strategy": strategy_name,
                    "weight": weight,
                },
            )

            order_record = await self._components["order_manager"].submit_order(order_request)

            logger.info(
                f"Executed {strategy_name} signal: {action_label} {quantity} {symbol} @ {current_price}",
                extra={
                    "order_id": order_record.order_id,
                    "status": order_record.status.value if hasattr(order_record.status, 'value') else str(order_record.status),
                    "strategy": strategy_name,
                    "side": side,
                    "quantity": quantity,
                },
            )

            # Audit log
            self._components["audit_logger"].log(
                action="trade_execution",
                actor="trading_engine",
                resource=f"order:{order_record.order_id}",
                details={
                    "strategy": strategy_name,
                    "symbol": symbol,
                    "side": side,
                    "quantity": quantity,
                    "price": current_price,
                    "confidence": signal_info.confidence,
                },
                status="success",
            )

        except Exception as e:
            logger.error(f"Failed to execute signal for {strategy_name}",
                         extra={"error": str(e), "direction": signal_info.direction})

    def _get_portfolio_value(self) -> float:
        """Get current portfolio value from position manager."""
        try:
            summary = self._components["position_manager"].get_position_summary()
            return summary.get("total_value", self._initial_capital)
        except Exception:
            return self._initial_capital

    async def shutdown(self):
        """Graceful shutdown of all components."""
        if not self._running and not self._components:
            return

        logger.info("Shutting down trading system...")
        self._running = False

        # Cancel all tasks
        for task in self._tasks:
            if not task.done():
                task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

        # Shutdown components in reverse dependency order
        shutdown_order = [
            # Layer 7: Monitoring (depends on nothing)
            "alert_manager", "metrics_collector", "health_check",
            # Layer 6: Governance & Security
            "kill_switch", "meta_drift", "model_registry",
            "key_manager", "audit_logger", "disaster_recovery", "reconciliation",
            # Layer 5: Execution
            "order_manager", "exchange_client", "slippage_model",
            # Layer 4: Portfolio & Risk
            "risk_governor", "risk_engine", "allocator", "position_manager",
            # Layer 3: Strategy Selection
            "strategy_selector", "rotation_engine",
            # Layer 2: EDM
            "drift_engine", "conditional_model", "crowding_detector", "significance_tester",
            # Layer 1: Regime Detection
            "regime_classifier", "structural_breaks",
            # Layer 0: Data Pipeline
            "feature_engine", "feature_store", "object_store", "timeseries_db", "data_gate", "outlier_detector",
            "binance", "okx", "coinbase",
        ]

        for name in shutdown_order:
            component = self._components.get(name)
            if component is None:
                continue

            # Try disconnect first (async), then close/stop
            try:
                if hasattr(component, 'disconnect') and asyncio.iscoroutinefunction(component.disconnect):
                    await component.disconnect()
                elif hasattr(component, 'disconnect'):
                    component.disconnect()
                elif hasattr(component, 'close') and asyncio.iscoroutinefunction(component.close):
                    await component.close()
                elif hasattr(component, 'close'):
                    component.close()
                elif hasattr(component, 'stop') and asyncio.iscoroutinefunction(component.stop):
                    await component.stop()
                elif hasattr(component, 'stop'):
                    component.stop()
                elif hasattr(component, 'reset'):
                    component.reset()
            except Exception as e:
                logger.warning(f"Error shutting down {name}", extra={"error": str(e)})

        self._components.clear()
        self._shutdown_event.set()
        logger.info("Trading system shutdown complete")

    def _signal_handler(self, signum, frame):
        """Handle OS signals for graceful shutdown."""
        logger.info(f"Received signal {signum}, initiating graceful shutdown...")
        self._running = False
        # If we have a running loop, schedule shutdown
        try:
            loop = asyncio.get_running_loop()
            if loop.is_running():
                loop.call_soon_threadsafe(lambda: asyncio.create_task(self.shutdown()))
        except RuntimeError:
            pass

    def get_status(self) -> Dict[str, Any]:
        """Get system status."""
        return {
            "running": self._running,
            "uptime": (datetime.now() - self._start_time).total_seconds() if self._start_time else 0,
            "components": list(self._components.keys()),
            "n_components": len(self._components),
            "active_tasks": len(self._tasks),
            "symbols": self._symbols,
            "timeframe": self._timeframe,
            "initial_capital": self._initial_capital,
        }


async def main():
    """Main entry point."""
    config_path = os.environ.get("CONFIG_PATH", "config/production.yaml")
    system = TradingSystem(config_path)

    try:
        await system.start()
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received")
    except Exception as e:
        logger.error("Fatal error", extra={"error": str(e)})
    finally:
        await system.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
