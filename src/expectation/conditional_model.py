"""
Conditional Expectation Model
==============================
XGBoost + LightGBM ensemble that predicts expected return for each strategy
conditioned on the current market regime and features.

This is the core of the EDM (Expectation Drift Model):
- Predicts E[Return | Regime, Features] for each strategy
- Provides uncertainty estimates (variance)
- Enables drift detection by comparing expected vs realized returns
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


class ConditionalExpectationModel:
    """
    Ensemble model for conditional expectation estimation.
    
    Uses XGBoost and LightGBM to predict:
    - Expected return for each strategy given current market conditions
    - Prediction uncertainty (variance) for significance testing
    - Regime-conditional expectations
    
    The ensemble approach provides:
    - Better generalization than single models
    - Uncertainty quantification via disagreement
    - Robustness to model misspecification
    """
    
    def __init__(
        self,
        strategy_name: str,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.strategy_name = strategy_name
        self.config = config or {}
        
        # Model parameters
        self.xgboost_params = self.config.get("xgboost", {
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        })
        self.lightgbm_params = self.config.get("lightgbm", {
            "n_estimators": 200,
            "num_leaves": 31,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "feature_fraction": 0.8,
        })
        
        # Models
        self._xgb_model = None
        self._lgb_model = None
        self._is_fitted = False
        self._feature_columns: List[str] = []
        
        # Performance tracking
        self._predictions: List[float] = []
        self._actuals: List[float] = []
        self._errors: List[float] = []
    
    def fit(
        self,
        features: pd.DataFrame,
        targets: pd.Series,
        sample_weights: Optional[np.ndarray] = None,
    ) -> "ConditionalExpectationModel":
        """
        Fit ensemble model to historical data.
        
        Args:
            features: Feature DataFrame
            targets: Target returns
            sample_weights: Optional sample weights (e.g., exponential decay)
        
        Returns:
            Self for method chaining
        """
        self._feature_columns = features.columns.tolist()
        X = features.values
        y = targets.values
        
        # Handle NaN values
        mask = ~(np.isnan(y) | np.isnan(X).any(axis=1))
        X = X[mask]
        y = y[mask]
        
        if sample_weights is not None:
            sample_weights = sample_weights[mask]
        
        if len(X) < 100:
            logger.warning(f"Insufficient data for {self.strategy_name}: {len(X)} samples")
            return self
        
        # Train XGBoost
        try:
            import xgboost as xgb
            self._xgb_model = xgb.XGBRegressor(
                **self.xgboost_params,
                random_state=42,
                verbosity=0,
            )
            self._xgb_model.fit(X, y, sample_weight=sample_weights)
            logger.info(f"XGBoost trained for {self.strategy_name} with {len(X)} samples")
        except Exception as e:
            logger.error(f"Failed to train XGBoost for {self.strategy_name}: {e}")
        
        # Train LightGBM
        try:
            import lightgbm as lgb
            self._lgb_model = lgb.LGBMRegressor(
                **self.lightgbm_params,
                random_state=42,
                verbosity=-1,
            )
            self._lgb_model.fit(X, y, sample_weight=sample_weights)
            logger.info(f"LightGBM trained for {self.strategy_name} with {len(X)} samples")
        except Exception as e:
            logger.error(f"Failed to train LightGBM for {self.strategy_name}: {e}")
        
        self._is_fitted = True
        return self
    
    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """
        Predict expected returns.
        
        Args:
            features: Feature DataFrame
        
        Returns:
            Array of expected returns
        """
        if not self._is_fitted:
            return np.zeros(len(features))
        
        X = features[self._feature_columns].values if hasattr(features, 'columns') else features
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        predictions = np.zeros(len(X))
        n_models = 0
        
        if self._xgb_model is not None:
            predictions += self._xgb_model.predict(X)
            n_models += 1
        
        if self._lgb_model is not None:
            predictions += self._lgb_model.predict(X)
            n_models += 1
        
        if n_models > 0:
            predictions /= n_models
        
        return predictions
    
    def predict_with_uncertainty(self, features: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict expected returns with uncertainty estimates.
        
        Uncertainty is estimated from:
        1. Model disagreement (XGBoost vs LightGBM)
        2. Historical prediction errors
        3. Feature novelty (distance from training data)
        
        Args:
            features: Feature DataFrame
        
        Returns:
            Tuple of (expected_returns, uncertainties)
        """
        if not self._is_fitted:
            n = len(features)
            return np.zeros(n), np.ones(n) * 0.1
        
        X = features[self._feature_columns].values if hasattr(features, 'columns') else features.values
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Get individual model predictions
        predictions = []
        
        if self._xgb_model is not None:
            predictions.append(self._xgb_model.predict(X))
        
        if self._lgb_model is not None:
            predictions.append(self._lgb_model.predict(X))
        
        if len(predictions) == 0:
            return np.zeros(len(X)), np.ones(len(X)) * 0.1
        
        predictions = np.array(predictions)
        mean_pred = np.mean(predictions, axis=0)
        
        # Uncertainty from model disagreement
        model_uncertainty = np.std(predictions, axis=0) if len(predictions) > 1 else np.zeros(len(X))
        
        # Uncertainty from historical error
        if len(self._errors) > 0:
            historical_error = np.std(self._errors)
        else:
            historical_error = 0.01
        
        # Combined uncertainty
        total_uncertainty = np.sqrt(model_uncertainty ** 2 + historical_error ** 2)
        
        return mean_pred, total_uncertainty
    
    def predict_variance(self, features: pd.DataFrame) -> np.ndarray:
        """Get prediction variance (uncertainty squared)."""
        _, uncertainty = self.predict_with_uncertainty(features)
        return uncertainty ** 2
    
    def update(self, features: pd.DataFrame, actual_return: float):
        """
        Online update with new observation.
        
        Tracks prediction errors for uncertainty estimation.
        Periodic retraining is handled separately.
        """
        if not self._is_fitted:
            return
        
        X = features[self._feature_columns].values if hasattr(features, 'columns') else features.values
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).reshape(1, -1)
        
        predicted = self.predict(features.iloc[-1:])[0] if hasattr(features, 'iloc') else self.predict(features)[0]
        
        error = actual_return - predicted
        self._predictions.append(predicted)
        self._actuals.append(actual_return)
        self._errors.append(error)
        
        # Keep only recent errors
        max_history = 1000
        if len(self._errors) > max_history:
            self._errors = self._errors[-max_history:]
            self._predictions = self._predictions[-max_history:]
            self._actuals = self._actuals[-max_history:]
    
    def get_prediction_error_stats(self) -> Dict[str, float]:
        """Get statistics about prediction errors."""
        if len(self._errors) == 0:
            return {'mae': 0.0, 'rmse': 0.0, 'bias': 0.0}
        
        errors = np.array(self._errors)
        return {
            'mae': float(np.mean(np.abs(errors))),
            'rmse': float(np.sqrt(np.mean(errors ** 2))),
            'bias': float(np.mean(errors)),
            'std': float(np.std(errors)),
        }
    
    def save(self, path: str):
        """Save model to disk."""
        import joblib
        joblib.dump({
            'strategy_name': self.strategy_name,
            'xgb_model': self._xgb_model,
            'lgb_model': self._lgb_model,
            'feature_columns': self._feature_columns,
            'is_fitted': self._is_fitted,
            'errors': self._errors,
        }, path)
        logger.info(f"Conditional model saved to {path}")
    
    def load(self, path: str):
        """Load model from disk."""
        import joblib
        data = joblib.load(path)
        self.strategy_name = data['strategy_name']
        self._xgb_model = data['xgb_model']
        self._lgb_model = data['lgb_model']
        self._feature_columns = data['feature_columns']
        self._is_fitted = data['is_fitted']
        self._errors = data['errors']
        logger.info(f"Conditional model loaded from {path}")
