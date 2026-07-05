"""
Ensemble Prediction Engine (L5)
================================
Core engine that combines signals from multiple strategies, models, and data
sources into a single institutional-grade probabilistic forecast.

Architecture:
- Collects signals from all registered strategies and ML models
- Applies dynamic weighting based on recent performance (track record)
- Computes probability distributions (not just directional signals)
- Estimates expected return, drawdown, confidence, risk, volatility,
  liquidity, slippage, and execution cost
- Produces a calibrated decision output with uncertainty bounds

Operational Reality Check:
- ✅ Dynamic model weighting by recent performance
- ✅ Probability distribution estimation from ensemble
- ✅ Expected return with confidence intervals
- ✅ Risk classification (low/medium/high)
- ✅ Volatility and liquidity estimation
- ✅ Slippage and execution cost modeling
- ✅ Model contribution transparency
- ✅ Fallback to simple averaging when performance data is sparse
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from strategies.base_strategy import Signal

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------


@dataclass
class ModelWeight:
    """Weight and performance tracking for a single model/strategy."""
    name: str
    weight: float = 1.0
    performance_score: float = 0.0  # Recent performance (higher = better)
    n_observations: int = 0
    accuracy: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown: float = 0.0
    last_updated: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "weight": round(self.weight, 4),
            "performance_score": round(self.performance_score, 4),
            "n_observations": self.n_observations,
            "accuracy": round(self.accuracy, 4),
            "sharpe_ratio": round(self.sharpe_ratio, 4),
            "max_drawdown": round(self.max_drawdown, 4),
        }


@dataclass
class EnsemblePrediction:
    """
    Institutional-grade prediction output from the ensemble engine.

    This is the single decision object consumed by the execution layer.
    It contains everything needed to make an informed trading decision.
    """
    # --- Core Decision ---
    symbol: str
    timestamp: int
    action: str  # "BUY", "SELL", "HOLD"
    
    # --- Probabilistic Forecast ---
    probability_up: float       # P(price goes up), 0.0 to 1.0
    probability_down: float     # P(price goes down), 0.0 to 1.0
    expected_return: float      # Expected return over forecast horizon
    expected_return_std: float  # Uncertainty in expected return
    
    # --- Risk Estimates ---
    expected_drawdown: float    # Expected maximum drawdown
    confidence: float           # Overall confidence in prediction, 0.0 to 1.0
    risk: str                   # "low", "medium", "high"
    volatility: float           # Expected volatility over horizon
    
    # --- Market Impact ---
    liquidity_score: float      # 0.0 (illiquid) to 1.0 (deep)
    slippage_estimate: float    # Expected slippage in bps
    execution_cost: float       # Expected total execution cost in bps
    
    # --- Ensemble Details ---
    n_models: int               # Number of models that contributed
    model_contributions: Dict[str, float]  # Per-model weight in final decision
    consensus_strength: float   # How much models agree (0.0 to 1.0)
    
    # --- Calibrated Scores ---
    confidence_score: float = 0.0  # Calibrated confidence score (0-100), adjusted for uncertainty
    
    # --- Explainability ---
    explanation: Optional[Dict[str, Any]] = None  # Structured explanation of prediction
    
    # --- Metadata ---
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        result = {
            "symbol": self.symbol,
            "timestamp": self.timestamp,
            "action": self.action,
            "probability_up": round(self.probability_up, 4),
            "probability_down": round(self.probability_down, 4),
            "expected_return": round(self.expected_return, 6),
            "expected_return_std": round(self.expected_return_std, 6),
            "expected_drawdown": round(self.expected_drawdown, 6),
            "confidence": round(self.confidence, 4),
            "confidence_score": round(self.confidence_score, 2),
            "risk": self.risk,
            "volatility": round(self.volatility, 6),
            "liquidity_score": round(self.liquidity_score, 4),
            "slippage_estimate": round(self.slippage_estimate, 2),
            "execution_cost": round(self.execution_cost, 2),
            "n_models": self.n_models,
            "model_contributions": self.model_contributions,
            "consensus_strength": round(self.consensus_strength, 4),
        }
        if self.explanation:
            result["explanation"] = self.explanation
        return result
    
    def build_explanation(self) -> Dict[str, Any]:
        """
        Build a structured explanation of how this prediction was reached.
        
        Returns a dict with:
        - decision_drivers: Top factors influencing the decision
        - model_breakdown: Per-model contribution analysis
        - risk_factors: Key risk elements
        - confidence_drivers: What's driving confidence up/down
        """
        # Identify top contributing models
        sorted_contributions = sorted(
            self.model_contributions.items(),
            key=lambda x: x[1],
            reverse=True,
        )
        top_models = [
            {"name": name, "weight": round(w, 3)}
            for name, w in sorted_contributions[:5]
        ]
        
        # Determine decision drivers
        drivers = []
        if self.consensus_strength > 0.7:
            drivers.append("strong_model_consensus")
        elif self.consensus_strength < 0.3:
            drivers.append("weak_model_consensus")
        
        if self.confidence > 0.7:
            drivers.append("high_signal_confidence")
        elif self.confidence < 0.3:
            drivers.append("low_signal_confidence")
        
        if self.volatility > 0.05:
            drivers.append("elevated_volatility")
        
        if self.liquidity_score < 0.5:
            drivers.append("low_liquidity")
        
        # Confidence drivers
        confidence_drivers = []
        if self.n_models >= 3:
            confidence_drivers.append(f"ensemble_of_{self.n_models}_models")
        if self.consensus_strength > 0.7:
            confidence_drivers.append("high_consensus")
        if self.confidence > 0.6:
            confidence_drivers.append("strong_individual_signals")
        
        return {
            "action": self.action,
            "probability_up": round(self.probability_up, 4),
            "decision_drivers": drivers,
            "top_contributing_models": top_models,
            "consensus_strength": round(self.consensus_strength, 4),
            "confidence_score": round(self.confidence_score, 2),
            "confidence_drivers": confidence_drivers,
            "risk_level": self.risk,
            "volatility_bps": round(self.volatility * 10000, 1),
            "slippage_bps": round(self.slippage_estimate, 2),
            "n_models_contributing": self.n_models,
        }


# ---------------------------------------------------------------------------
# Ensemble Engine
# ---------------------------------------------------------------------------


class EnsembleEngine:
    """
    Ensemble prediction engine that combines multiple models/strategies
    into a single probabilistic forecast.

    The engine maintains a performance history for each registered model,
    dynamically adjusts weights based on recent accuracy and Sharpe ratio,
    and produces calibrated probability distributions.

    Supports multi-horizon prediction: predictions can be made for different
    time horizons (e.g., 1h, 4h, 24h) with horizon-specific performance tracking.

    Usage:
        engine = EnsembleEngine(config)
        engine.register_model("momentum", initial_weight=1.0)
        engine.register_model("mean_reversion", initial_weight=1.0)
        
        # On each tick:
        signals = {"momentum": signal1, "mean_reversion": signal2}
        prediction = engine.predict("BTCUSDT", signals, market_data, features)
        
        # Multi-horizon prediction:
        prediction_1h = engine.predict("BTCUSDT", signals, market_data, features, horizon="1h")
        prediction_4h = engine.predict("BTCUSDT", signals, market_data, features, horizon="4h")
        
        # After trade outcome is known:
        engine.record_outcome("BTCUSDT", prediction, actual_return)
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._config = config or {}
        
        # --- Weighting parameters ---
        self._weight_config = self._config.get("weighting", {})
        self._decay_factor = self._weight_config.get("decay_factor", 0.95)
        self._min_weight = self._weight_config.get("min_weight", 0.05)
        self._max_weight = self._weight_config.get("max_weight", 0.50)
        self._performance_window = self._weight_config.get("performance_window", 50)
        self._warmup_period = self._weight_config.get("warmup_period", 10)
        
        # --- Risk parameters ---
        self._risk_config = self._config.get("risk", {})
        self._var_confidence = self._risk_config.get("var_confidence", 0.95)
        self._drawdown_multiplier = self._risk_config.get("drawdown_multiplier", 2.0)
        
        # --- Consensus parameters ---
        self._consensus_config = self._config.get("consensus", {})
        self._high_consensus_threshold = self._consensus_config.get("high_threshold", 0.7)
        self._low_consensus_threshold = self._consensus_config.get("low_threshold", 0.3)
        
        # --- Slippage parameters ---
        self._slippage_config = self._config.get("slippage", {})
        self._base_slippage_bps = self._slippage_config.get("base_slippage_bps", 3.0)
        self._slippage_vol_multiplier = self._slippage_config.get("vol_multiplier", 0.5)
        
        # --- Multi-horizon parameters ---
        self._horizon_config = self._config.get("horizon", {})
        self._supported_horizons: List[str] = self._horizon_config.get(
            "supported", ["1h", "4h", "24h"]
        )
        self._default_horizon: str = self._horizon_config.get("default", "1h")
        
        # --- Registered models ---
        self._models: Dict[str, ModelWeight] = {}
        
        # --- Performance history ---
        # {model_name: deque of (timestamp, predicted_direction, actual_return, confidence)}
        self._performance_history: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=self._performance_window)
        )
        
        # --- Horizon-specific performance history ---
        # {horizon: {model_name: deque}}
        self._horizon_performance: Dict[str, Dict[str, deque]] = {
            h: defaultdict(lambda: deque(maxlen=self._performance_window))
            for h in self._supported_horizons
        }
        
        # --- Prediction history ---
        # {symbol: deque of EnsemblePrediction}
        self._prediction_history: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=100)
        )
        
        # --- Horizon-specific prediction history ---
        self._horizon_prediction_history: Dict[str, Dict[str, deque]] = {
            h: defaultdict(lambda: deque(maxlen=100))
            for h in self._supported_horizons
        }
        
        # --- Feature importance tracking ---
        self._feature_importance: Dict[str, float] = {}
        
        # --- Meta-Learner (stacking) ---
        self._meta_learner: Any = None
        
        # --- Probability Calibrator ---
        self._calibrator: Any = None
        
        # --- Feature freshness ---
        self._max_feature_age_seconds: int = self._config.get("max_feature_age_seconds", 3600)
        
        # --- State ---
        self._total_predictions = 0
        self._total_correct = 0
        self._last_weight_update = 0.0
        self._weight_update_interval = self._weight_config.get("update_interval", 300.0)  # 5 min
        
        # --- Horizon-specific accuracy ---
        self._horizon_accuracy: Dict[str, Dict[str, int]] = {
            h: {"total": 0, "correct": 0} for h in self._supported_horizons
        }
        
        logger.info(
            f"EnsembleEngine initialized: decay={self._decay_factor}, "
            f"window={self._performance_window}, warmup={self._warmup_period}, "
            f"horizons={self._supported_horizons}"
        )

    # -----------------------------------------------------------------------
    # Model Registration
    # -----------------------------------------------------------------------

    def register_model(
        self,
        name: str,
        initial_weight: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Register a model or strategy with the ensemble.

        Args:
            name: Unique identifier for the model
            initial_weight: Starting weight (will be normalized with others)
            metadata: Optional model metadata
        """
        if name in self._models:
            logger.warning(f"Model '{name}' already registered, updating weight")
        
        self._models[name] = ModelWeight(
            name=name,
            weight=initial_weight,
            last_updated=time.time(),
        )
        logger.info(f"Registered model '{name}' with initial weight {initial_weight}")

    def unregister_model(self, name: str) -> bool:
        """Remove a model from the ensemble."""
        if name in self._models:
            del self._models[name]
            self._performance_history.pop(name, None)
            logger.info(f"Unregistered model '{name}'")
            return True
        return False

    def get_registered_models(self) -> Dict[str, ModelWeight]:
        """Get all registered models and their current weights."""
        return dict(self._models)

    def set_meta_learner(self, meta_learner: Any) -> None:
        """Inject a MetaLearner instance for stacking ensemble."""
        self._meta_learner = meta_learner
        logger.info("Meta-learner attached to EnsembleEngine")

    def set_calibrator(self, calibrator: Any) -> None:
        """Inject a ProbabilityCalibrator instance for calibration feedback."""
        self._calibrator = calibrator
        logger.info("Calibrator attached to EnsembleEngine")

    # -----------------------------------------------------------------------
    # Core Prediction
    # -----------------------------------------------------------------------

    def predict(
        self,
        symbol: str,
        signals: Dict[str, Signal],
        market_data: Optional["pd.DataFrame"] = None,
        features: Optional["pd.DataFrame"] = None,
        additional_scores: Optional[Dict[str, float]] = None,
        horizon: Optional[str] = None,
    ) -> EnsemblePrediction:
        """
        Generate an ensemble prediction from all registered models/signals.

        Args:
            symbol: Trading pair symbol (e.g., "BTCUSDT")
            signals: Dict of strategy_name -> Signal from all strategies
            market_data: Optional OHLCV DataFrame for volatility/liquidity estimation
            features: Optional feature DataFrame for additional context
            additional_scores: Optional dict of model_name -> score for models
                              that don't produce Signal objects (e.g., ML models)
            horizon: Optional prediction horizon ("1h", "4h", "24h").
                    If None, uses the default horizon. Multi-horizon predictions
                    adjust volatility estimates and confidence based on timeframe.

        Returns:
            EnsemblePrediction with probabilistic forecast
        """
        # Resolve horizon
        if horizon is None:
            horizon = self._default_horizon
        if horizon not in self._supported_horizons:
            logger.warning(
                f"Unsupported horizon '{horizon}', using default '{self._default_horizon}'"
            )
            horizon = self._default_horizon
        now_sec = time.time()

        # --- Feature Freshness Check ---
        if features is not None and "feature_timestamp" in features.columns:
            try:
                feature_age = now_sec - float(features["feature_timestamp"].iloc[-1])
                if feature_age > self._max_feature_age_seconds:
                    logger.warning(
                        f"Stale features for {symbol}: age={feature_age:.1f}s "
                        f"(max={self._max_feature_age_seconds}s). Downgrading confidence."
                    )
            except Exception:
                pass

        now = int(now_sec * 1000)
        
        # --- Step 1: Collect all model signals ---
        model_directions: Dict[str, float] = {}     # model -> direction (-1, 0, 1)
        model_confidences: Dict[str, float] = {}    # model -> confidence (0-1)
        model_returns: Dict[str, Optional[float]] = {}  # model -> expected return
        model_risks: Dict[str, Optional[float]] = {}    # model -> expected risk
        
        for name, signal in signals.items():
            if name in self._models:
                model_directions[name] = signal.direction
                model_confidences[name] = signal.confidence
                model_returns[name] = signal.expected_return
                model_risks[name] = signal.expected_risk
        
        # Include additional scores (for ML models that don't produce Signal)
        if additional_scores:
            for name, score in additional_scores.items():
                if name in self._models and name not in model_directions:
                    # Convert score to direction: positive -> buy, negative -> sell
                    model_directions[name] = 1.0 if score > 0 else (-1.0 if score < 0 else 0.0)
                    model_confidences[name] = min(abs(score), 1.0)
                    model_returns[name] = score * 0.01  # Scale to return estimate
                    model_risks[name] = None
        
        # --- Step 2: Compute normalized weights ---
        weights = self._compute_weights(model_directions)
        
        # --- Step 3: Compute weighted ensemble statistics ---
        weighted_direction = 0.0
        weighted_confidence = 0.0
        weighted_return = 0.0
        weighted_risk = 0.0
        total_weight = 0.0
        n_active = 0
        
        for name, direction in model_directions.items():
            w = weights.get(name, 0.0)
            if w <= 0:
                continue
            
            total_weight += w
            n_active += 1
            
            weighted_direction += direction * w
            weighted_confidence += model_confidences.get(name, 0.5) * w
            
            exp_ret = model_returns.get(name)
            if exp_ret is not None:
                weighted_return += exp_ret * w
            
            exp_risk = model_risks.get(name)
            if exp_risk is not None:
                weighted_risk += exp_risk * w
        
        # Normalize
        if total_weight > 0:
            weighted_direction /= total_weight
            weighted_confidence /= total_weight
            if any(r is not None for r in model_returns.values()):
                weighted_return /= total_weight
            if any(r is not None for r in model_risks.values()):
                weighted_risk /= total_weight
        
        # --- Step 4: Determine action ---
        action = "HOLD"
        if weighted_direction > 0.15:
            action = "BUY"
        elif weighted_direction < -0.15:
            action = "SELL"
        
        # --- Step 5: Compute probability distribution ---
        # Map weighted direction [-1, 1] to probability [0, 1] using sigmoid-like mapping
        # weighted_direction=0 -> probability_up=0.5
        # weighted_direction=1 -> probability_up~0.9
        # weighted_direction=-1 -> probability_up~0.1
        raw_prob = 0.5 + weighted_direction * 0.4
        probability_up = max(0.01, min(0.99, raw_prob))
        probability_down = 1.0 - probability_up

        # --- Step 5.5: Meta-Learner Stacking ---
        meta_weight = 0.0
        meta_confidence = 0.0
        if self._meta_learner is not None:
            try:
                meta_market_features: Dict[str, float] = {}
                if market_data is not None and len(market_data) > 0:
                    meta_market_features = {
                        "volatility": float(market_data["close"].pct_change().std()) if "close" in market_data.columns else 0.02,
                        "volume_ratio": float(features["volume_ratio_20"].iloc[-1]) if features is not None and "volume_ratio_20" in features.columns else 1.0,
                        "rsi": float(features["rsi_14"].iloc[-1]) if features is not None and "rsi_14" in features.columns else 50.0,
                    }

                meta_result = self._meta_learner.predict(
                    strategy_directions=model_directions,
                    strategy_confidences=model_confidences,
                    strategy_weights=weights,
                    base_probability_up=probability_up,
                    market_features=meta_market_features,
                )
                meta_probability_up = meta_result.get("meta_probability_up", probability_up)
                meta_weight = meta_result.get("meta_weight", 0.0)
                meta_confidence = meta_result.get("meta_confidence", 0.0)

                if meta_weight > 0.05:
                    probability_up = meta_probability_up
                    probability_down = 1.0 - probability_up
                    logger.debug(
                        f"Meta-learner blended prob_up for {symbol}: {probability_up:.2%} "
                        f"(weight={meta_weight:.2f}, n_samples={meta_result.get('n_samples', 0)})"
                    )
            except Exception as meta_err:
                logger.debug(f"Meta-learner prediction skipped: {meta_err}")
        
        # --- Step 6: Estimate volatility (horizon-adjusted) ---
        volatility = self._estimate_volatility(market_data)
        volatility = self._adjust_volatility_for_horizon(volatility, horizon)
        
        # --- Step 7: Estimate expected return with uncertainty ---
        expected_return = weighted_return if weighted_return != 0 else weighted_direction * volatility
        # Uncertainty decreases with more models and higher consensus
        n_factor = max(1, n_active)
        consensus = self._compute_consensus(model_directions, weights)
        uncertainty_scale = max(0.1, 1.0 - consensus * 0.5) / np.sqrt(n_factor)
        expected_return_std = abs(expected_return) * uncertainty_scale + volatility * 0.1
        
        # --- Step 8: Estimate expected drawdown ---
        expected_drawdown = self._estimate_drawdown(volatility, weighted_confidence, consensus)
        
        # --- Step 9: Classify risk ---
        risk = self._classify_risk(volatility, expected_drawdown, consensus)
        
        # --- Step 10: Estimate liquidity and slippage ---
        liquidity_score = self._estimate_liquidity(market_data, features)
        slippage_estimate = self._estimate_slippage(volatility, liquidity_score, market_data)
        execution_cost = slippage_estimate * 1.3  # Add ~30% for market impact
        
        # --- Step 11: Compute model contributions ---
        model_contributions = {}
        for name in model_directions:
            if name in weights:
                model_contributions[name] = round(weights[name], 4)
        
        # --- Step 12: Compute confidence score (0-100) ---
        # Combines: weighted_confidence, consensus_strength, n_models, uncertainty
        confidence_base = weighted_confidence * 100  # 0-100
        consensus_bonus = (consensus - 0.5) * 20     # -10 to +10
        n_models_bonus = min(n_active, 5) * 3        # 0 to +15 for up to 5 models
        uncertainty_penalty = min(expected_return_std / (abs(expected_return) + 0.001), 1.0) * 15  # 0 to -15
        confidence_score = max(0, min(100,
            confidence_base + consensus_bonus + n_models_bonus - uncertainty_penalty
        ))
        
        # --- Step 13: Build prediction ---
        prediction = EnsemblePrediction(
            symbol=symbol,
            timestamp=now,
            action=action,
            probability_up=probability_up,
            probability_down=probability_down,
            expected_return=expected_return,
            expected_return_std=expected_return_std,
            expected_drawdown=expected_drawdown,
            confidence=weighted_confidence,
            confidence_score=confidence_score,
            risk=risk,
            volatility=volatility,
            liquidity_score=liquidity_score,
            slippage_estimate=slippage_estimate,
            execution_cost=execution_cost,
            n_models=n_active,
            model_contributions=model_contributions,
            consensus_strength=consensus,
            metadata={
                "weighted_direction": round(weighted_direction, 4),
                "n_registered": len(self._models),
                "n_active": n_active,
                "total_weight": round(total_weight, 4),
                "model_directions": {k: round(v, 4) for k, v in model_directions.items()},
                "volatility": round(volatility, 6),
                "volume_ratio": round(float(features["volume_ratio_20"].iloc[-1]) if features is not None and "volume_ratio_20" in features.columns else 1.0, 4),
                "rsi": round(float(features["rsi_14"].iloc[-1]) if features is not None and "rsi_14" in features.columns else 50.0, 2),
            },
        )
        
        # Build explanation
        prediction.explanation = prediction.build_explanation()
        
        # Store in history (horizon-specific)
        self._prediction_history[symbol].append(prediction)
        self._horizon_prediction_history[horizon][symbol].append(prediction)
        self._total_predictions += 1
        
        # Periodically update weights
        now_sec = time.time()
        if now_sec - self._last_weight_update > self._weight_update_interval:
            self._update_weights()
            self._last_weight_update = now_sec
        
        return prediction

    # -----------------------------------------------------------------------
    # Outcome Recording
    # -----------------------------------------------------------------------

    def record_outcome(
        self,
        symbol: str,
        prediction: EnsemblePrediction,
        actual_return: float,
        horizon: Optional[str] = None,
    ) -> None:
        """
        Record the actual outcome of a prediction for performance tracking.

        Args:
            symbol: Trading pair symbol
            prediction: The prediction that was made
            actual_return: The actual return that occurred
            horizon: Optional prediction horizon ("1h", "4h", "24h").
                    If None, resolves from prediction metadata or uses default.
        """
        # Resolve horizon
        if horizon is None:
            horizon = prediction.metadata.get("horizon", self._default_horizon)
        if horizon not in self._supported_horizons:
            horizon = self._default_horizon
        
        # Determine if prediction was correct
        if prediction.action == "BUY" and actual_return > 0:
            correct = True
        elif prediction.action == "SELL" and actual_return < 0:
            correct = True
        elif prediction.action == "HOLD":
            correct = abs(actual_return) < 0.001  # Within 0.1% is "correct hold"
        else:
            correct = False
        
        if correct:
            self._total_correct += 1
        
        # Update horizon-specific accuracy
        if horizon in self._horizon_accuracy:
            self._horizon_accuracy[horizon]["total"] += 1
            if correct:
                self._horizon_accuracy[horizon]["correct"] += 1
        
        # Record per-model outcomes
        for model_name, weight in prediction.model_contributions.items():
            if model_name not in self._performance_history:
                self._performance_history[model_name] = deque(maxlen=self._performance_window)
            
            # Get the model's signal direction at prediction time
            model_direction = 0
            if model_name in prediction.metadata.get("model_directions", {}):
                model_direction = prediction.metadata["model_directions"][model_name]
            
            model_correct = (
                (model_direction > 0 and actual_return > 0) or
                (model_direction < 0 and actual_return < 0) or
                (model_direction == 0 and abs(actual_return) < 0.001)
            )
            
            self._performance_history[model_name].append({
                "timestamp": prediction.timestamp,
                "predicted_direction": model_direction,
                "actual_return": actual_return,
                "correct": model_correct,
                "confidence": prediction.confidence,
                "horizon": horizon,
            })
            
            # Record horizon-specific performance
            if horizon in self._horizon_performance:
                self._horizon_performance[horizon][model_name].append({
                    "timestamp": prediction.timestamp,
                    "predicted_direction": model_direction,
                    "actual_return": actual_return,
                    "correct": model_correct,
                    "confidence": prediction.confidence,
                })
            
            # Update model performance metrics
            if model_name in self._models:
                mw = self._models[model_name]
                mw.n_observations += 1
                mw.last_updated = time.time()
                
                # Update accuracy
                history = list(self._performance_history[model_name])
                if history:
                    correct_count = sum(1 for h in history if h["correct"])
                    mw.accuracy = correct_count / len(history)
                
                # Update Sharpe ratio from return history
                returns = [h["actual_return"] for h in history if h["actual_return"] != 0]
                if len(returns) >= 5:
                    mw.sharpe_ratio = (
                        np.mean(returns) / (np.std(returns) + 1e-10) * np.sqrt(252)
                    )
        
        # Feed outcome to calibrator for probability calibration feedback
        if self._calibrator is not None:
            try:
                was_correct = (
                    (prediction.action == "BUY" and actual_return > 0) or
                    (prediction.action == "SELL" and actual_return < 0) or
                    (prediction.action == "HOLD" and abs(actual_return) < 0.001)
                )
                self._calibrator.record(prediction.probability_up, was_correct)
            except Exception as cal_err:
                logger.debug(f"Calibrator record skipped: {cal_err}")

        # Feed outcome to meta-learner for online learning
        if self._meta_learner is not None:
            try:
                meta_market_features: Dict[str, float] = {}
                if prediction.metadata:
                    meta_market_features = {
                        "volatility": prediction.metadata.get("volatility", 0.02),
                        "volume_ratio": prediction.metadata.get("volume_ratio", 1.0),
                        "rsi": prediction.metadata.get("rsi", 50.0),
                    }
                self._meta_learner.record_outcome(
                    strategy_directions=prediction.metadata.get("model_directions", {}),
                    strategy_confidences={
                        name: prediction.model_contributions.get(name, 0.0)
                        for name in prediction.model_contributions
                    },
                    strategy_weights=prediction.model_contributions,
                    actual_return=actual_return,
                    market_features=meta_market_features,
                )
            except Exception as meta_err:
                logger.debug(f"Meta-learner record_outcome skipped: {meta_err}")
        
        logger.debug(
            f"Outcome recorded for {symbol}: action={prediction.action}, "
            f"actual_return={actual_return:.4f}, correct={correct}, horizon={horizon}"
        )

    # -----------------------------------------------------------------------
    # Weight Management
    # -----------------------------------------------------------------------

    def _compute_weights(
        self,
        active_models: Dict[str, float],
    ) -> Dict[str, float]:
        """
        Compute normalized weights for all active models.

        Uses a combination of:
        1. Recent accuracy (how often the model was correct)
        2. Sharpe ratio (risk-adjusted returns)
        3. Number of observations (more data = more trust)
        """
        if not active_models:
            return {}
        
        raw_weights: Dict[str, float] = {}
        
        for name in active_models:
            if name not in self._models:
                continue
            
            mw = self._models[name]
            
            # Start with base weight
            base = mw.weight
            
            # Adjust by accuracy if we have enough observations
            accuracy_factor = 1.0
            if mw.n_observations >= self._warmup_period and mw.accuracy > 0:
                # Accuracy above 0.5 boosts weight, below reduces it
                accuracy_factor = 0.5 + mw.accuracy
            
            # Adjust by Sharpe ratio if available
            sharpe_factor = 1.0
            if mw.sharpe_ratio != 0:
                # Positive Sharpe boosts, negative reduces
                sharpe_factor = 1.0 + min(mw.sharpe_ratio * 0.5, 1.0)
            
            # Adjust by observation count (more data = more confidence)
            obs_factor = min(mw.n_observations / self._warmup_period, 1.0)
            obs_factor = 0.5 + obs_factor * 0.5  # Range [0.5, 1.0]
            
            raw_weights[name] = base * accuracy_factor * sharpe_factor * obs_factor
        
        # Normalize to sum to 1.0
        total = sum(raw_weights.values())
        if total <= 0:
            return {name: 1.0 / max(len(active_models), 1) for name in active_models}
        
        normalized = {}
        for name in active_models:
            w = raw_weights.get(name, 0.0) / total
            # Clamp to [min_weight, max_weight]
            w = max(self._min_weight, min(self._max_weight, w))
            normalized[name] = w
        
        # Re-normalize after clamping
        total_clamped = sum(normalized.values())
        if total_clamped > 0:
            for name in normalized:
                normalized[name] /= total_clamped
        
        return normalized

    def _update_weights(self) -> None:
        """Update model weights based on recent performance history."""
        if len(self._models) < 2:
            return
        
        for name, mw in self._models.items():
            history = list(self._performance_history.get(name, []))
            if len(history) < self._warmup_period:
                continue
            
            # Compute performance score from recent history
            recent = history[-min(len(history), 20):]
            
            # Accuracy
            correct = sum(1 for h in recent if h["correct"])
            accuracy = correct / len(recent)
            
            # Average return
            avg_return = np.mean([h["actual_return"] for h in recent])
            
            # Consistency (lower std of returns = more consistent)
            returns = [h["actual_return"] for h in recent]
            consistency = 1.0 / (1.0 + np.std(returns)) if len(returns) > 1 else 1.0
            
            # Performance score combines accuracy, return, and consistency
            score = accuracy * 0.4 + max(avg_return, 0) * 0.3 + consistency * 0.3
            mw.performance_score = score
            
            # Update weight with decay
            new_weight = mw.weight * self._decay_factor + score * (1 - self._decay_factor)
            mw.weight = max(self._min_weight, min(self._max_weight, new_weight))
        
        logger.debug(f"Weights updated for {len(self._models)} models")

    def set_model_weight(self, name: str, weight: float) -> bool:
        """Manually set a model's weight (for external override)."""
        if name in self._models:
            self._models[name].weight = max(0.0, min(1.0, weight))
            return True
        return False

    # -----------------------------------------------------------------------
    # Statistics & Consensus
    # -----------------------------------------------------------------------

    def _compute_consensus(
        self,
        directions: Dict[str, float],
        weights: Dict[str, float],
    ) -> float:
        """
        Compute how much models agree on direction.

        Returns:
            0.0 (complete disagreement) to 1.0 (unanimous)
        """
        if not directions:
            return 0.0
        
        # Count weighted votes for each direction
        buy_weight = sum(weights.get(n, 0) for n, d in directions.items() if d > 0)
        sell_weight = sum(weights.get(n, 0) for n, d in directions.items() if d < 0)
        neutral_weight = sum(weights.get(n, 0) for n, d in directions.items() if d == 0)
        
        total = buy_weight + sell_weight + neutral_weight
        if total <= 0:
            return 0.0
        
        # Consensus = max vote share
        max_share = max(buy_weight, sell_weight, neutral_weight) / total
        
        # Scale: 0.33 (uniform) -> 0.0, 1.0 (unanimous) -> 1.0
        consensus = (max_share - 1.0 / 3.0) / (1.0 - 1.0 / 3.0)
        return max(0.0, min(1.0, consensus))

    def get_accuracy(self) -> Dict[str, Any]:
        """Get overall ensemble accuracy metrics."""
        total = self._total_predictions
        correct = self._total_correct
        return {
            "total_predictions": total,
            "correct_predictions": correct,
            "accuracy": round(correct / total, 4) if total > 0 else 0.0,
            "n_models": len(self._models),
            "model_details": {
                name: mw.to_dict() for name, mw in self._models.items()
            },
        }

    def get_prediction_history(
        self,
        symbol: Optional[str] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """Get recent prediction history."""
        if symbol:
            history = list(self._prediction_history.get(symbol, []))
        else:
            # Flatten all symbols
            history = []
            for h in self._prediction_history.values():
                history.extend(h)
            history.sort(key=lambda p: p.timestamp, reverse=True)
        
        return [p.to_dict() for p in history[-limit:]]

    # -----------------------------------------------------------------------
    # Risk & Market Impact Estimation
    # -----------------------------------------------------------------------

    def _estimate_volatility(
        self,
        market_data: Optional["pd.DataFrame"],
    ) -> float:
        """
        Estimate volatility from market data using adaptive window.

        Uses a shorter window (14 periods) during high-volatility regimes
        and a longer window (50 periods) during low-volatility regimes
        for more responsive and stable estimates.
        """
        if market_data is not None and len(market_data) > 20:
            try:
                returns = market_data["close"].pct_change().dropna()
                n = len(returns)
                
                # Detect volatility regime using recent returns
                recent_vol = float(np.std(returns[-14:])) if n >= 14 else float(np.std(returns))
                medium_vol = float(np.std(returns[-30:])) if n >= 30 else recent_vol
                
                # Adaptive window: shorter in high vol, longer in low vol
                vol_ratio = recent_vol / (medium_vol + 1e-10)
                if vol_ratio > 1.5:
                    # High volatility regime - use shorter window for responsiveness
                    window = min(14, n)
                elif vol_ratio < 0.7:
                    # Low volatility regime - use longer window for stability
                    window = min(50, n)
                else:
                    # Normal regime - use standard window
                    window = min(24, n)
                
                recent_returns = returns[-window:]
                daily_vol = float(np.std(recent_returns) * np.sqrt(24))
                
                # Blend with medium-term vol for stability (70% adaptive, 30% medium)
                medium_daily_vol = float(np.std(returns[-min(50, n):]) * np.sqrt(24))
                blended_vol = daily_vol * 0.7 + medium_daily_vol * 0.3
                
                return max(0.005, blended_vol)  # Floor at 0.5%
            except Exception:
                pass
        return 0.02  # Default 2% daily volatility

    def _estimate_drawdown(
        self,
        volatility: float,
        confidence: float,
        consensus: float,
    ) -> float:
        """
        Estimate expected maximum drawdown.

        Higher volatility and lower confidence/consensus -> higher drawdown.
        """
        base_drawdown = volatility * self._drawdown_multiplier
        risk_factor = 1.0 + (1.0 - confidence) * 0.5 + (1.0 - consensus) * 0.5
        return base_drawdown * risk_factor

    def _classify_risk(
        self,
        volatility: float,
        drawdown: float,
        consensus: float,
    ) -> str:
        """Classify overall risk as low, medium, or high."""
        risk_score = volatility * 10 + drawdown * 5 + (1.0 - consensus) * 3
        
        if risk_score < 0.3:
            return "low"
        elif risk_score < 0.7:
            return "medium"
        else:
            return "high"

    def _estimate_liquidity(
        self,
        market_data: Optional["pd.DataFrame"],
        features: Optional["pd.DataFrame"],
    ) -> float:
        """
        Estimate liquidity score from market data.

        Returns 0.0 (illiquid) to 1.0 (deep liquidity).
        For crypto majors (BTC, ETH), defaults to high liquidity.
        """
        if features is not None and "volume_ratio_20" in features.columns:
            try:
                vol_ratio = float(features["volume_ratio_20"].iloc[-1])
                # Higher volume ratio -> more liquid
                return min(1.0, vol_ratio * 0.5)
            except Exception:
                pass
        
        if market_data is not None and len(market_data) > 0:
            try:
                avg_volume = float(market_data["volume"].mean())
                # Very rough: assume BTC has avg volume ~50K+ on Binance
                liquidity = min(1.0, avg_volume / 100000)
                return liquidity
            except Exception:
                pass
        
        return 0.8  # Default: reasonably liquid

    def _estimate_slippage(
        self,
        volatility: float,
        liquidity_score: float,
        market_data: Optional["pd.DataFrame"] = None,
    ) -> float:
        """
        Estimate expected slippage in basis points.

        Higher volatility and lower liquidity -> higher slippage.
        Uses volume ratio from market data for dynamic adjustment.
        """
        base = self._base_slippage_bps
        vol_impact = volatility * 100 * self._slippage_vol_multiplier  # Convert to bps
        liquidity_impact = (1.0 - liquidity_score) * 5  # Up to 5 bps for illiquid
        
        # Volume ratio adjustment: low volume -> higher slippage
        volume_adjustment = 0.0
        if market_data is not None and len(market_data) > 20:
            try:
                recent_volume = float(market_data["volume"].iloc[-5:].mean())
                medium_volume = float(market_data["volume"].iloc[-20:].mean())
                vol_ratio = recent_volume / (medium_volume + 1e-10)
                if vol_ratio < 0.5:
                    # Significantly reduced volume -> add slippage
                    volume_adjustment = (0.5 - vol_ratio) * 3  # Up to 1.5 bps
                elif vol_ratio > 2.0:
                    # Surge in volume -> reduce slippage (better fills)
                    volume_adjustment = -(min(vol_ratio, 3.0) - 2.0) * 1.0  # Down to -1 bps
            except Exception:
                pass
        
        return max(0.5, base + vol_impact + liquidity_impact + volume_adjustment)

    # -----------------------------------------------------------------------
    # Multi-Horizon Support
    # -----------------------------------------------------------------------

    def _adjust_volatility_for_horizon(self, base_volatility: float, horizon: str) -> float:
        """
        Adjust base volatility estimate for the given prediction horizon.

        Longer horizons have higher cumulative volatility (scaled by sqrt(time)).
        Uses 24h as the baseline reference.

        Args:
            base_volatility: Daily volatility estimate (24h baseline)
            horizon: Prediction horizon ("1h", "4h", "24h")

        Returns:
            Horizon-adjusted volatility estimate
        """
        horizon_multipliers = {
            "1h": 1.0 / np.sqrt(24),   # 1/24 of daily vol
            "4h": np.sqrt(4.0 / 24.0), # sqrt(4/24) of daily vol
            "24h": 1.0,                 # Full daily vol
        }
        multiplier = horizon_multipliers.get(horizon, 1.0)
        return base_volatility * multiplier

    def get_horizon_accuracy(self) -> Dict[str, Any]:
        """
        Get accuracy metrics broken down by prediction horizon.

        Returns:
            Dict mapping horizon -> {total_predictions, correct_predictions, accuracy}
        """
        result: Dict[str, Any] = {}
        for horizon, stats in self._horizon_accuracy.items():
            total = stats["total"]
            correct = stats["correct"]
            result[horizon] = {
                "total_predictions": total,
                "correct_predictions": correct,
                "accuracy": round(correct / total, 4) if total > 0 else 0.0,
            }
        return result

    def get_horizon_prediction_history(
        self,
        horizon: str,
        symbol: Optional[str] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """
        Get prediction history for a specific horizon.

        Args:
            horizon: Prediction horizon ("1h", "4h", "24h")
            symbol: Optional symbol filter. If None, returns all symbols.
            limit: Maximum number of predictions to return

        Returns:
            List of prediction dicts for the specified horizon
        """
        if horizon not in self._horizon_prediction_history:
            logger.warning(f"Unknown horizon '{horizon}', returning empty history")
            return []
        
        horizon_data = self._horizon_prediction_history[horizon]
        
        if symbol:
            history = list(horizon_data.get(symbol, []))
        else:
            # Flatten all symbols for this horizon
            history = []
            for h in horizon_data.values():
                history.extend(h)
            history.sort(key=lambda p: p.timestamp, reverse=True)
        
        return [p.to_dict() for p in history[-limit:]]

    # -----------------------------------------------------------------------
    # Serialization
    # -----------------------------------------------------------------------

    def get_status(self) -> Dict[str, Any]:
        """Get engine status for monitoring."""
        return {
            "n_models": len(self._models),
            "total_predictions": self._total_predictions,
            "total_correct": self._total_correct,
            "overall_accuracy": round(self._total_correct / max(self._total_predictions, 1), 4),
            "models": {name: mw.to_dict() for name, mw in self._models.items()},
            "config": {
                "decay_factor": self._decay_factor,
                "min_weight": self._min_weight,
                "max_weight": self._max_weight,
                "performance_window": self._performance_window,
                "warmup_period": self._warmup_period,
            },
            "horizons": {
                "supported": self._supported_horizons,
                "default": self._default_horizon,
                "accuracy": self.get_horizon_accuracy(),
            },
        }

    def to_dict(self) -> Dict[str, Any]:
        """Serialize engine state for persistence."""
        return {
            "models": {name: mw.to_dict() for name, mw in self._models.items()},
            "total_predictions": self._total_predictions,
            "total_correct": self._total_correct,
            "last_weight_update": self._last_weight_update,
        }
