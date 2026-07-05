"""
Model Registry (L5)
===================
Manages model versioning, performance tracking, and lifecycle management
for all ML models in the system (conditional expectation models, regime
detection, etc.).

Operational Reality Check:
- ✅ Model versioning with semantic versioning
- ✅ Performance tracking across versions
- ✅ Automatic retirement of stale models
- ✅ Audit trail for all model changes
- ✅ A/B comparison between model versions
"""

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class ModelStatus:
    """Model lifecycle statuses."""
    PENDING = "pending"
    TRAINING = "training"
    VALIDATING = "validating"
    ACTIVE = "active"
    DEGRADED = "degraded"
    RETIRED = "retired"
    FAILED = "failed"


@dataclass
class ModelVersion:
    """A single model version record."""
    model_id: str
    version: str
    model_type: str  # "xgboost", "lightgbm", "gmm", etc.
    purpose: str  # "conditional_expectation", "regime_detection", etc.
    status: str = ModelStatus.PENDING
    created_at: int = field(default_factory=lambda: int(time.time() * 1000))
    activated_at: Optional[int] = None
    retired_at: Optional[int] = None
    metrics: Dict[str, float] = field(default_factory=dict)
    parameters: Dict[str, Any] = field(default_factory=dict)
    features_used: List[str] = field(default_factory=list)
    training_data_range: Optional[Dict[str, int]] = None
    file_path: Optional[str] = None
    checksum: Optional[str] = None
    notes: str = ""

    @property
    def age_days(self) -> float:
        """Get model age in days."""
        now = self.retired_at or int(time.time() * 1000)
        return (now - self.created_at) / (1000 * 86400)

    @property
    def is_active(self) -> bool:
        return self.status == ModelStatus.ACTIVE

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "version": self.version,
            "model_type": self.model_type,
            "purpose": self.purpose,
            "status": self.status,
            "created_at": self.created_at,
            "activated_at": self.activated_at,
            "retired_at": self.retired_at,
            "metrics": self.metrics,
            "features_used": self.features_used,
            "notes": self.notes,
        }


class ModelRegistry:
    """
    Central registry for all ML models in the system.

    Manages:
    - Model versioning and lifecycle
    - Performance tracking across versions
    - Automatic retirement of stale/degraded models
    - Audit trail for all model operations
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}

        gov_config = config.get("governance", {}) if config else {}
        registry_config = gov_config.get("model_registry", {})

        self.max_versions = registry_config.get("max_versions", 10)
        self.retirement_days = registry_config.get("retirement_days", 90)
        self.audit_enabled = registry_config.get("audit_enabled", True)

        # Storage
        self._models: Dict[str, List[ModelVersion]] = {}  # model_id -> versions
        self._active_models: Dict[str, ModelVersion] = {}  # purpose -> active version
        self._audit_log: List[Dict[str, Any]] = []

    def register_model(
        self,
        model_type: str,
        purpose: str,
        parameters: Optional[Dict[str, Any]] = None,
        features_used: Optional[List[str]] = None,
        notes: str = "",
    ) -> ModelVersion:
        """
        Register a new model version.

        Args:
            model_type: Type of model ("xgboost", "lightgbm", "gmm", etc.)
            purpose: Model purpose identifier
            parameters: Model hyperparameters
            features_used: List of feature names used
            notes: Additional notes

        Returns:
            New ModelVersion instance
        """
        model_id = f"{purpose}_{model_type}"

        # Initialize version list if needed
        if model_id not in self._models:
            self._models[model_id] = []

        # Determine next version number
        existing = self._models[model_id]
        next_version = len(existing) + 1
        version_str = f"v{next_version}.0.0"

        # Enforce max versions - retire oldest
        if len(existing) >= self.max_versions:
            oldest = min(existing, key=lambda v: v.created_at)
            if oldest.is_active:
                self.deactivate_model(oldest.model_id, oldest.version)
            oldest.status = ModelStatus.RETIRED
            oldest.retired_at = int(time.time() * 1000)
            self._audit("retire", oldest.model_id, oldest.version, "Max versions reached")

        # Create new version
        model_version = ModelVersion(
            model_id=model_id,
            version=version_str,
            model_type=model_type,
            purpose=purpose,
            parameters=parameters or {},
            features_used=features_used or [],
            notes=notes,
        )

        self._models[model_id].append(model_version)
        self._audit("register", model_id, version_str, f"New {model_type} model registered")

        logger.info(f"Registered model {model_id} version {version_str}")
        return model_version

    def activate_model(self, model_id: str, version: str) -> bool:
        """
        Activate a model version for production use.

        Args:
            model_id: Model identifier
            version: Version string

        Returns:
            True if activation was successful
        """
        model_version = self._get_version(model_id, version)
        if model_version is None:
            logger.warning(f"Model {model_id} version {version} not found")
            return False

        # Deactivate current active model for this purpose
        purpose = model_version.purpose
        if purpose in self._active_models:
            current = self._active_models[purpose]
            if current.model_id != model_id or current.version != version:
                current.status = ModelStatus.RETIRED
                current.retired_at = int(time.time() * 1000)
                self._audit("deactivate", current.model_id, current.version, "Superseded by new version")

        # Activate new version
        model_version.status = ModelStatus.ACTIVE
        model_version.activated_at = int(time.time() * 1000)
        self._active_models[purpose] = model_version

        self._audit("activate", model_id, version, "Model activated for production")
        logger.info(f"Activated model {model_id} version {version}")
        return True

    def deactivate_model(self, model_id: str, version: str) -> bool:
        """
        Deactivate a model version.

        Args:
            model_id: Model identifier
            version: Version string

        Returns:
            True if deactivation was successful
        """
        model_version = self._get_version(model_id, version)
        if model_version is None:
            return False

        model_version.status = ModelStatus.RETIRED
        model_version.retired_at = int(time.time() * 1000)

        # Remove from active if it was active
        purpose = model_version.purpose
        if purpose in self._active_models and self._active_models[purpose].version == version:
            del self._active_models[purpose]

        self._audit("deactivate", model_id, version, "Model deactivated")
        logger.info(f"Deactivated model {model_id} version {version}")
        return True

    def update_metrics(
        self,
        model_id: str,
        version: str,
        metrics: Dict[str, float],
    ) -> bool:
        """
        Update performance metrics for a model version.

        Args:
            model_id: Model identifier
            version: Version string
            metrics: Dict of metric name -> value

        Returns:
            True if update was successful
        """
        model_version = self._get_version(model_id, version)
        if model_version is None:
            return False

        model_version.metrics.update(metrics)

        # Check for degradation
        if self._is_degraded(model_version):
            model_version.status = ModelStatus.DEGRADED
            self._audit("degraded", model_id, version, f"Model degraded: {metrics}")

        return True

    def get_active_model(self, purpose: str) -> Optional[ModelVersion]:
        """
        Get the currently active model for a purpose.

        Args:
            purpose: Model purpose identifier

        Returns:
            Active ModelVersion or None
        """
        return self._active_models.get(purpose)

    def get_model_versions(self, model_id: str) -> List[ModelVersion]:
        """Get all versions of a model."""
        return self._models.get(model_id, [])

    def compare_versions(
        self,
        model_id: str,
        version_a: str,
        version_b: str,
    ) -> Dict[str, Any]:
        """
        Compare two model versions.

        Args:
            model_id: Model identifier
            version_a: First version
            version_b: Second version

        Returns:
            Dict with comparison results
        """
        model_a = self._get_version(model_id, version_a)
        model_b = self._get_version(model_id, version_b)

        if model_a is None or model_b is None:
            return {"error": "One or both versions not found"}

        # Compare metrics
        metric_comparison = {}
        all_metrics = set(list(model_a.metrics.keys()) + list(model_b.metrics.keys()))
        for metric in all_metrics:
            val_a = model_a.metrics.get(metric)
            val_b = model_b.metrics.get(metric)
            if val_a is not None and val_b is not None:
                diff = val_b - val_a
                diff_pct = (diff / abs(val_a) * 100) if val_a != 0 else float('inf')
                metric_comparison[metric] = {
                    "version_a": val_a,
                    "version_b": val_b,
                    "difference": round(diff, 6),
                    "difference_pct": round(diff_pct, 2),
                }

        return {
            "model_id": model_id,
            "version_a": version_a,
            "version_b": version_b,
            "version_a_metrics": model_a.metrics,
            "version_b_metrics": model_b.metrics,
            "metric_comparison": metric_comparison,
            "version_a_status": model_a.status,
            "version_b_status": model_b.status,
        }

    def retire_stale_models(self) -> List[str]:
        """
        Retire models that have exceeded the retirement age.

        Returns:
            List of retired model version strings
        """
        retired = []
        now = int(time.time() * 1000)
        cutoff = now - (self.retirement_days * 86400 * 1000)

        for model_id, versions in self._models.items():
            for version in versions:
                if version.is_active and version.created_at < cutoff:
                    self.deactivate_model(model_id, version.version)
                    retired.append(f"{model_id}:{version.version}")
                    self._audit("retire_stale", model_id, version.version, "Exceeded retirement age")

        if retired:
            logger.info(f"Retired {len(retired)} stale models: {retired}")

        return retired

    def get_model_summary(self) -> Dict[str, Any]:
        """Get summary of all registered models."""
        active_count = sum(
            1 for versions in self._models.values()
            for v in versions if v.is_active
        )
        total_count = sum(len(versions) for versions in self._models.values())

        return {
            "total_models": len(self._models),
            "total_versions": total_count,
            "active_versions": active_count,
            "retired_versions": total_count - active_count,
            "models": {
                model_id: {
                    "versions": len(versions),
                    "active_version": next(
                        (v.version for v in versions if v.is_active), None
                    ),
                    "latest_version": versions[-1].version if versions else None,
                }
                for model_id, versions in self._models.items()
            },
        }

    def get_audit_log(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get recent audit log entries."""
        return self._audit_log[-limit:]

    def _get_version(self, model_id: str, version: str) -> Optional[ModelVersion]:
        """Get a specific model version."""
        versions = self._models.get(model_id, [])
        for v in versions:
            if v.version == version:
                return v
        return None

    def _is_degraded(self, model_version: ModelVersion) -> bool:
        """Check if a model is degraded based on metrics."""
        # Define degradation thresholds per metric
        degradation_thresholds = {
            "accuracy": 0.40,
            "precision": 0.40,
            "recall": 0.40,
            "f1_score": 0.40,
            "r2_score": 0.30,
            "sharpe_ratio": 0.0,
        }

        for metric, threshold in degradation_thresholds.items():
            if metric in model_version.metrics:
                if model_version.metrics[metric] < threshold:
                    return True

        return False

    def _audit(self, action: str, model_id: str, version: str, details: str):
        """Add an audit log entry."""
        if not self.audit_enabled:
            return

        self._audit_log.append({
            "timestamp": int(time.time() * 1000),
            "action": action,
            "model_id": model_id,
            "version": version,
            "details": details,
        })

    def reset(self):
        """Reset the registry."""
        self._models.clear()
        self._active_models.clear()
        self._audit_log.clear()
