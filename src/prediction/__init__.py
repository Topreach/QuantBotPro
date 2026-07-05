"""
Prediction Module
=================
Ensemble prediction engine, deep learning models, probability calibration,
reinforcement learning agents, statistical models, hyperparameter tuning,
and continuous learning pipeline for the AI Quantitative Investment Platform.

This module transforms raw strategy signals into institutional-grade
probabilistic forecasts with calibrated confidence and uncertainty estimates.
"""

from .ensemble_engine import EnsembleEngine, EnsemblePrediction, ModelWeight
from .calibration import ProbabilityCalibrator, CalibrationResult
from .continuous_learner import ContinuousLearner, ModelPerformanceSnapshot, RetrainTrigger
from .deep_learning import (
    DeepLearningEngine,
    DeepLearningPrediction,
    ModelArchitecture,
    TrainingStatus,
    create_deep_learning_model,
)
from .reinforcement_learning import (
    PPOAgent,
    DQNAgent,
    RLTradingEngine,
    RLSignal,
    RLExperience,
    RLAlgorithm,
    AgentMode,
    ReplayBuffer,
    create_rl_agent,
)
from .statistical_models import (
    ARIMAModel,
    GARCHModel,
    KalmanFilterModel,
    StatisticalModelEngine,
    StatisticalPrediction,
    StatisticalModelType,
    create_statistical_engine,
)
from .hyperparameter_tuner import (
    HyperparameterTuner,
    TuningResult,
    TrialResult,
    SearchAlgorithm,
    TuningTarget,
    create_hyperparameter_tuner,
)

__all__ = [
    # Ensemble
    "EnsembleEngine",
    "EnsemblePrediction",
    "ModelWeight",
    # Calibration
    "ProbabilityCalibrator",
    "CalibrationResult",
    # Continuous Learning
    "ContinuousLearner",
    "ModelPerformanceSnapshot",
    "RetrainTrigger",
    # Deep Learning
    "DeepLearningEngine",
    "DeepLearningPrediction",
    "ModelArchitecture",
    "TrainingStatus",
    "create_deep_learning_model",
    # Reinforcement Learning
    "PPOAgent",
    "DQNAgent",
    "RLTradingEngine",
    "RLSignal",
    "RLExperience",
    "RLAlgorithm",
    "AgentMode",
    "ReplayBuffer",
    "create_rl_agent",
    # Statistical Models
    "ARIMAModel",
    "GARCHModel",
    "KalmanFilterModel",
    "StatisticalModelEngine",
    "StatisticalPrediction",
    "StatisticalModelType",
    "create_statistical_engine",
    # Hyperparameter Tuning
    "HyperparameterTuner",
    "TuningResult",
    "TrialResult",
    "SearchAlgorithm",
    "TuningTarget",
    "create_hyperparameter_tuner",
]
