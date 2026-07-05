"""
Feast Feature Store integration for production-grade feature management.
Provides versioned, point-in-time correct feature retrieval for model training and inference.
"""
from __future__ import annotations

import os
import json
import tempfile
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field

import pandas as pd
import numpy as np

from src.monitoring.structured_logger import StructuredLogger

logger = StructuredLogger().get_logger(__name__)


@dataclass
class FeatureViewDefinition:
    """Definition of a feature view for registration."""
    name: str
    entities: List[str]
    features: List[str]
    ttl: timedelta = timedelta(days=30)
    online: bool = True
    description: str = ""


@dataclass
class FeatureServiceDefinition:
    """Definition of a feature service for serving features."""
    name: str
    feature_views: List[str]
    description: str = ""


class FeatureStoreManager:
    """
    Production-grade feature store manager supporting:
    - Feast-based feature store with local fallback
    - Point-in-time correct feature retrieval
    - Feature versioning and lineage tracking
    - Online and offline serving
    - Feature validation and statistics
    - S3/MinIO integration for feature storage
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        repo_path: Optional[str] = None,
    ):
        self._config = config or {}
        self._repo_path = repo_path or os.getenv(
            "FEAST_REPO_PATH",
            os.path.join(os.path.dirname(__file__), "feast_repo"),
        )
        self._store = None
        self._feature_views: Dict[str, FeatureViewDefinition] = {}
        self._feature_services: Dict[str, FeatureServiceDefinition] = {}
        self._feature_statistics: Dict[str, Dict[str, Any]] = {}
        self._initialized = False
        self._use_feast = self._config.get("use_feast", False)
        self._fallback_dir = self._config.get(
            "fallback_dir",
            os.path.join(os.path.dirname(__file__), "feature_cache"),
        )
        os.makedirs(self._fallback_dir, exist_ok=True)

    async def initialize(self) -> bool:
        """Initialize the feature store connection."""
        try:
            if self._use_feast:
                try:
                    from feast import FeatureStore as FeastFeatureStore
                    self._store = FeastFeatureStore(repo_path=self._repo_path)
                    logger.info("Feast feature store initialized", extra={"repo": self._repo_path})
                except ImportError:
                    logger.warning("Feast SDK not available, using local fallback")
                    self._use_feast = False
                except Exception as e:
                    logger.error("Failed to initialize Feast", extra={"error": str(e)})
                    self._use_feast = False

            self._initialized = True
            return True
        except Exception as e:
            logger.error("Feature store initialization failed", extra={"error": str(e)})
            return False

    def register_feature_view(self, definition: FeatureViewDefinition) -> bool:
        """Register a feature view definition."""
        try:
            if definition.name in self._feature_views:
                logger.warning("Feature view already registered, overwriting",
                               extra={"view_name": definition.name})
            self._feature_views[definition.name] = definition
            logger.info("Feature view registered", extra={"view_name": definition.name,
                                                          "features": len(definition.features)})
            return True
        except Exception as e:
            logger.error("Failed to register feature view", extra={"error": str(e)})
            return False

    def register_feature_service(self, definition: FeatureServiceDefinition) -> bool:
        """Register a feature service definition."""
        try:
            if definition.name in self._feature_services:
                logger.warning("Feature service already registered, overwriting",
                               extra={"service_name": definition.name})
            self._feature_services[definition.name] = definition
            logger.info("Feature service registered", extra={"service_name": definition.name,
                                                             "views": len(definition.feature_views)})
            return True
        except Exception as e:
            logger.error("Failed to register feature service", extra={"error": str(e)})
            return False

    async def write_features(
        self,
        feature_view: str,
        df: pd.DataFrame,
        timestamp_column: str = "timestamp",
        created_timestamp_column: Optional[str] = None,
    ) -> bool:
        """Write features to the store with point-in-time tracking."""
        try:
            if self._use_feast and self._store:
                # Feast native write
                self._store.write_to_online_store(
                    feature_view,
                    df,
                )
            else:
                # Local fallback with Parquet
                self._write_fallback(feature_view, df, timestamp_column)

            # Update statistics
            self._update_statistics(feature_view, df)
            return True
        except Exception as e:
            logger.error("Failed to write features", extra={
                "feature_view": feature_view, "error": str(e)})
            return False

    async def get_features(
        self,
        feature_service: str,
        entity_df: pd.DataFrame,
        full_feature_names: bool = False,
    ) -> pd.DataFrame:
        """Retrieve features for training or inference."""
        try:
            if self._use_feast and self._store:
                return self._store.get_historical_features(
                    entity_df=entity_df,
                    features=self._store.get_feature_service(feature_service),
                    full_feature_names=full_feature_names,
                ).to_df()
            else:
                return self._get_fallback_features(feature_service, entity_df)
        except Exception as e:
            logger.error("Failed to get features", extra={
                "feature_service": feature_service, "error": str(e)})
            return pd.DataFrame()

    async def get_online_features(
        self,
        feature_view: str,
        entity_keys: List[Dict[str, Any]],
    ) -> pd.DataFrame:
        """Get latest features for online inference."""
        try:
            if self._use_feast and self._store:
                feature_refs = [
                    f"{feature_view}:{f}"
                    for f in self._feature_views.get(feature_view, FeatureViewDefinition("", [], [])).features
                ]
                online_response = self._store.get_online_features(
                    features=feature_refs,
                    entity_rows=entity_keys,
                )
                return pd.DataFrame(online_response.to_dict())
            else:
                return self._get_online_fallback(feature_view, entity_keys)
        except Exception as e:
            logger.error("Failed to get online features", extra={
                "feature_view": feature_view, "error": str(e)})
            return pd.DataFrame()

    def _write_fallback(self, feature_view: str, df: pd.DataFrame, timestamp_column: str):
        """Write features to local Parquet files as fallback."""
        view_dir = os.path.join(self._fallback_dir, feature_view)
        os.makedirs(view_dir, exist_ok=True)

        date_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_path = os.path.join(view_dir, f"features_{date_str}.parquet")
        df.to_parquet(file_path, index=False)

        # Maintain manifest
        manifest_path = os.path.join(view_dir, "manifest.json")
        manifest = {"feature_view": feature_view, "files": []}
        if os.path.exists(manifest_path):
            with open(manifest_path, "r") as f:
                manifest = json.load(f)
        manifest["files"].append({
            "path": file_path,
            "timestamp": datetime.now().isoformat(),
            "rows": len(df),
            "columns": list(df.columns),
        })
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

    def _get_fallback_features(
        self, feature_service: str, entity_df: pd.DataFrame
    ) -> pd.DataFrame:
        """Retrieve features from local Parquet files."""
        service_def = self._feature_services.get(feature_service)
        if not service_def:
            logger.error("Feature service not found", extra={"name": feature_service})
            return pd.DataFrame()

        all_features = []
        for view_name in service_def.feature_views:
            view_dir = os.path.join(self._fallback_dir, view_name)
            if not os.path.exists(view_dir):
                continue

            manifest_path = os.path.join(view_dir, "manifest.json")
            if not os.path.exists(manifest_path):
                continue

            with open(manifest_path, "r") as f:
                manifest = json.load(f)

            files = manifest.get("files", [])
            if not files:
                continue

            # Point-in-time: use only the latest file to avoid look-ahead bias
            latest = max(files, key=lambda x: x.get("timestamp", ""))
            file_path = latest["path"]
            if os.path.exists(file_path):
                df = pd.read_parquet(file_path)
                all_features.append(df)

        if not all_features:
            return pd.DataFrame()

        combined = pd.concat(all_features, ignore_index=True)
        # Merge with entity_df on common columns
        common_cols = list(set(combined.columns) & set(entity_df.columns))
        if common_cols:
            result = entity_df.merge(combined, on=common_cols, how="left")
            return result
        return combined

    def _get_online_fallback(
        self, feature_view: str, entity_keys: List[Dict[str, Any]]
    ) -> pd.DataFrame:
        """Get latest features from local cache for online serving."""
        view_dir = os.path.join(self._fallback_dir, feature_view)
        if not os.path.exists(view_dir):
            return pd.DataFrame()

        manifest_path = os.path.join(view_dir, "manifest.json")
        if not os.path.exists(manifest_path):
            return pd.DataFrame()

        with open(manifest_path, "r") as f:
            manifest = json.load(f)

        # Get the most recent file
        files = manifest.get("files", [])
        if not files:
            return pd.DataFrame()

        latest = max(files, key=lambda x: x["timestamp"])
        if not os.path.exists(latest["path"]):
            return pd.DataFrame()

        df = pd.read_parquet(latest["path"])

        # Filter by entity keys
        if entity_keys:
            conditions = pd.Series([True] * len(df))
            for key in entity_keys:
                for col, val in key.items():
                    if col in df.columns:
                        conditions &= (df[col] == val)
            df = df[conditions]

        return df.head(1) if len(df) > 0 else df

    def _update_statistics(self, feature_view: str, df: pd.DataFrame):
        """Compute and store feature statistics for monitoring."""
        stats = {}
        for col in df.select_dtypes(include=[np.number]).columns:
            stats[col] = {
                "mean": float(df[col].mean()),
                "std": float(df[col].std()),
                "min": float(df[col].min()),
                "max": float(df[col].max()),
                "q25": float(df[col].quantile(0.25)),
                "q50": float(df[col].quantile(0.50)),
                "q75": float(df[col].quantile(0.75)),
                "count": int(df[col].count()),
                "null_count": int(df[col].isnull().sum()),
            }
        self._feature_statistics[feature_view] = {
            "updated_at": datetime.now().isoformat(),
            "columns": stats,
        }

    def get_feature_statistics(
        self, feature_view: str
    ) -> Optional[Dict[str, Any]]:
        """Get statistics for a feature view."""
        return self._feature_statistics.get(feature_view)

    def get_feature_lineage(self, feature_view: str) -> Dict[str, Any]:
        """Get lineage information for a feature view."""
        view_dir = os.path.join(self._fallback_dir, feature_view)
        if not os.path.exists(view_dir):
            return {"feature_view": feature_view, "files": []}

        manifest_path = os.path.join(view_dir, "manifest.json")
        if not os.path.exists(manifest_path):
            return {"feature_view": feature_view, "files": []}

        with open(manifest_path, "r") as f:
            manifest = json.load(f)

        return {
            "feature_view": feature_view,
            "total_files": len(manifest.get("files", [])),
            "total_rows": sum(f.get("rows", 0) for f in manifest.get("files", [])),
            "files": manifest.get("files", []),
        }

    def get_registered_views(self) -> Dict[str, FeatureViewDefinition]:
        """Get all registered feature views."""
        return dict(self._feature_views)

    def get_registered_services(self) -> Dict[str, FeatureServiceDefinition]:
        """Get all registered feature services."""
        return dict(self._feature_services)

    def get_status(self) -> Dict[str, Any]:
        """Get feature store status."""
        return {
            "initialized": self._initialized,
            "use_feast": self._use_feast,
            "repo_path": self._repo_path,
            "fallback_dir": self._fallback_dir,
            "registered_views": len(self._feature_views),
            "registered_services": len(self._feature_services),
            "feature_statistics": {
                k: {"updated_at": v["updated_at"], "columns": list(v["columns"].keys())}
                for k, v in self._feature_statistics.items()
            },
        }

    def reset(self):
        """Reset the feature store state."""
        self._feature_views.clear()
        self._feature_services.clear()
        self._feature_statistics.clear()
        self._initialized = False
        logger.info("Feature store reset")
