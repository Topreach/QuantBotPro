"""
Component Bootstrap
===================
Initializes engine components and registers strategies.
Extracted from api/server.py to reduce file size and improve organization.
"""

import logging
from typing import Any, Dict, Optional

from api.config import api_config
from utils.config_loader import ConfigLoader

logger = logging.getLogger(__name__)


def _register_strategies(strategy_selector, config: Optional[Dict[str, Any]] = None) -> None:
    """Register all trading strategies with the strategy selector."""
    from strategies.momentum import MomentumStrategy
    from strategies.mean_reversion import MeanReversionStrategy
    from strategies.liquidation import LiquidationStrategy
    from strategies.basis_carry import BasisCarryStrategy
    from strategies.gamma_scalping import GammaScalpingStrategy
    from strategies.cash import CashStrategy
    from strategies.grid import GridStrategy
    from strategies.arbitrage import ArbitrageStrategy
    from strategies.scalping import ScalpingStrategy
    from strategies.swing import SwingStrategy
    from strategies.openai_strategy import OpenAIStrategy

    strategy_configs = config.get("strategies", {}) if config else {}

    strategy_classes = {
        "momentum": MomentumStrategy,
        "mean_reversion": MeanReversionStrategy,
        "liquidation": LiquidationStrategy,
        "basis_carry": BasisCarryStrategy,
        "gamma_scalping": GammaScalpingStrategy,
        "cash": CashStrategy,
        "grid": GridStrategy,
        "arbitrage": ArbitrageStrategy,
        "scalping": ScalpingStrategy,
        "swing": SwingStrategy,
        "openai": OpenAIStrategy,
    }

    strategies = []
    for name, cls in strategy_classes.items():
        cfg = strategy_configs.get(name, {})
        if cfg.get("enabled", True):
            strategies.append(cls(cfg))
        else:
            logger.info(f"Strategy '{name}' is disabled in config, skipping registration")

    strategy_selector.register_strategies(strategies)


def _init_engine_components(app: Any) -> Dict[str, Any]:
    """Initialize engine components and store them in app.state.

    This creates default/empty instances so the dashboard APIs return
    meaningful data rather than crashing with None references.
    """
    # Load system config
    loader = ConfigLoader()
    config = loader.load()

    # --- Position Manager ---
    from portfolio.position_manager import PositionManager
    position_manager = PositionManager()

    # --- Allocator ---
    from portfolio.allocator import UncertaintyAwareAllocator
    allocator = UncertaintyAwareAllocator(config=config.get("allocator", {}))

    # --- Risk Governor ---
    from portfolio.risk_governor import RiskGovernor
    risk_governor = RiskGovernor(config=config.get("risk_governor", {}))

    # --- Kill Switch ---
    from governance.kill_switch import KillSwitch
    kill_switch = KillSwitch(config=config.get("kill_switch", {}))

    # --- Strategy Selector ---
    from selection.strategy_selector import StrategySelector
    from expectation.drift_engine import DriftEngine
    from expectation.crowding_detector import CrowdingDetector
    drift_engine = DriftEngine(config=config.get("drift", {}))
    crowding_detector = CrowdingDetector(config=config.get("crowding", {}))
    strategy_selector = StrategySelector(
        drift_engine=drift_engine,
        crowding_detector=crowding_detector,
        config=config.get("selection", {}),
    )

    # Register all strategies for live predictions
    _register_strategies(strategy_selector, config=config)

    # --- Risk Engine ---
    from portfolio.risk_engine import RiskEngine
    risk_engine = RiskEngine(config=config.get("risk", {}))

    # --- Kelly Sizing ---
    from portfolio.optimization.kelly_sizing import KellySizing
    kelly_sizing = KellySizing(config=config.get("kelly", {}))

    # --- Alert Manager ---
    from monitoring.alert_manager import AlertManager
    alert_manager = AlertManager(config=config.get("alerts", {}))

    # --- On-chain Collector ---
    from alternative_data.onchain_metrics import OnChainMetricsCollector
    onchain_collector = OnChainMetricsCollector(config=config.get("onchain", {}))

    # --- Social Sentiment Collector ---
    from alternative_data.social_sentiment import SocialSentimentCollector
    sentiment_collector = SocialSentimentCollector(config=config.get("sentiment", {}))

    # --- Sentiment Service (for prediction integration) ---
    from api.services.sentiment_service import SentimentService
    sentiment_service = SentimentService(collector=sentiment_collector)

    # --- Metrics Collector ---
    from monitoring.metrics_collector import MetricsCollector
    metrics_collector = MetricsCollector(config=config.get("metrics", {}))

    # --- Audit Logger ---
    from security.audit_logger import AuditLogger
    audit_logger = AuditLogger(config=config.get("audit", {}))

    # --- Slippage Model ---
    from execution.slippage_model import SlippageModel
    slippage_model = SlippageModel(config=config.get("slippage", {}))

    # --- Meta Drift Monitor ---
    from governance.meta_drift import MetaDriftMonitor
    meta_drift_monitor = MetaDriftMonitor(config=config.get("meta_drift", {}))

    # --- Rotation Engine ---
    from selection.rotation_engine import RotationEngine
    rotation_engine = RotationEngine(config=config.get("rotation", {}))

    # --- Phase 1: Ensemble Prediction Engine ---
    from prediction import EnsembleEngine
    ensemble_config = config.get("ensemble", {})
    ensemble_engine = EnsembleEngine(config=ensemble_config)

    # Register all strategies with the ensemble engine
    for s_name in strategy_selector.strategy_names:
        ensemble_engine.register_model(s_name, initial_weight=1.0)

    logger.info(
        f"EnsembleEngine initialized with {len(strategy_selector.strategy_names)} strategies"
    )

    # --- Phase 1: Probability Calibrator ---
    from prediction import ProbabilityCalibrator
    calibrator_config = config.get("calibration", {})
    probability_calibrator = ProbabilityCalibrator(config=calibrator_config)
    logger.info("ProbabilityCalibrator initialized")

    # --- Phase 1: Continuous Learner ---
    from prediction import ContinuousLearner
    learner_config = config.get("continuous_learning", {})
    continuous_learner = ContinuousLearner(config=learner_config)
    logger.info("ContinuousLearner initialized")

    # --- Phase 2: Meta-Learner (Stacking Ensemble) ---
    from prediction.meta_learner import MetaLearner
    meta_learner = MetaLearner(config=config.get("meta_learner", {}))
    logger.info("MetaLearner initialized")

    # --- Phase 4: Adaptive AI Controller ---
    from governance.adaptive_controller import AdaptiveController
    adaptive_controller = AdaptiveController(config=config.get("adaptive_controller", {}))
    logger.info("AdaptiveController initialized")

    # --- Phase 2: Explanation Engine (XAI) ---
    from copilot.explanation_engine import ExplanationEngine
    explanation_engine = ExplanationEngine(config=config.get("explanation", {}))
    logger.info("ExplanationEngine initialized")

    # --- Phase 3: Copy Trading Engine ---
    from copilot.copy_trading_engine import CopyTradingEngine
    copy_trading_engine = CopyTradingEngine(config=config.get("copy_trading", {}))
    logger.info("CopyTradingEngine initialized")

    # --- Phase 3: Team Collaboration Engine ---
    from copilot.team_collaboration import TeamCollaborationEngine
    team_collaboration_engine = TeamCollaborationEngine(config=config.get("team_collaboration", {}))
    logger.info("TeamCollaborationEngine initialized")

    # --- Initial capital ---
    portfolio_config = config.get("portfolio", {})
    initial_capital = portfolio_config.get("initial_capital", 10000.0)

    # Store everything in app.state
    app.state.position_manager = position_manager
    app.state.allocator = allocator
    app.state.risk_governor = risk_governor
    app.state.kill_switch = kill_switch
    app.state.drift_engine = drift_engine
    app.state.crowding_detector = crowding_detector
    app.state.strategy_selector = strategy_selector
    app.state.risk_engine = risk_engine
    app.state.kelly_sizing = kelly_sizing
    app.state.alert_manager = alert_manager
    app.state.onchain_collector = onchain_collector
    app.state.sentiment_collector = sentiment_collector
    app.state.sentiment_service = sentiment_service
    app.state.metrics_collector = metrics_collector
    app.state.audit_logger = audit_logger
    app.state.slippage_model = slippage_model
    app.state.meta_drift_monitor = meta_drift_monitor
    app.state.rotation_engine = rotation_engine
    app.state.ensemble_engine = ensemble_engine
    app.state.probability_calibrator = probability_calibrator
    app.state.continuous_learner = continuous_learner
    app.state.meta_learner = meta_learner
    app.state.adaptive_controller = adaptive_controller
    app.state.explanation_engine = explanation_engine
    app.state.copy_trading_engine = copy_trading_engine
    app.state.team_collaboration_engine = team_collaboration_engine
    app.state.latest_ensemble_prediction = None
    app.state.initial_capital = initial_capital
    app.state.current_equity = initial_capital
    app.state.current_exposure = 0.0
    app.state.base_currency = getattr(api_config, "base_currency", "USDT")

    # ── Paper Trading Manager ─────────────────────────────────
    from portfolio.paper_trading import PaperTradingManager
    paper_trading_config = {
        "default_capital": getattr(api_config, "paper_trading_default_capital", 1000.0),
        "fee_rate": getattr(api_config, "paper_trading_fee_rate", 0.001),
        "margin_rate": getattr(api_config, "paper_trading_margin_rate", 0.1),
        "base_currency": getattr(api_config, "base_currency", "USDT"),
        "max_trade_history": 500,
        "max_equity_points": 10000,
    }
    paper_trading_manager = PaperTradingManager(config=paper_trading_config)
    app.state.paper_trading_manager = paper_trading_manager
    logger.info(
        "Paper trading manager initialized (default_capital=%.2f %s, mode=%s)",
        paper_trading_config["default_capital"],
        paper_trading_config["base_currency"],
        getattr(api_config, "trading_mode", "paper"),
    )

    logger.info(f"Engine components initialized (initial_capital={initial_capital})")
    return {
        "position_manager": position_manager,
        "allocator": allocator,
        "risk_governor": risk_governor,
        "kill_switch": kill_switch,
    }
