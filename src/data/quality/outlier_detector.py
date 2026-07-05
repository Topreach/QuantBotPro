"""
Advanced outlier detection for market data quality.
Provides statistical, ML-based, and domain-specific outlier detection methods.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
from collections import deque

import logging

logger = logging.getLogger(__name__)


class OutlierMethod(Enum):
    """Supported outlier detection methods."""
    ZSCORE = "zscore"
    IQR = "iqr"
    MAD = "mad"
    ISOLATION_FOREST = "isolation_forest"
    LOF = "lof"
    DBSCAN = "dbscan"
    ROLLING_ZSCORE = "rolling_zscore"


@dataclass
class OutlierResult:
    """Result of an outlier detection check."""
    is_outlier: bool
    score: float
    method: str
    threshold: float
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class OutlierReport:
    """Comprehensive outlier detection report."""
    timestamp: str
    symbol: str
    field: str
    value: float
    results: List[OutlierResult]
    consensus: bool  # True if majority of methods agree it's an outlier
    severity: str  # "none", "low", "medium", "high", "critical"


class OutlierDetector:
    """
    Multi-method outlier detector for market data quality.
    Combines statistical, robust, and ML-based approaches for reliable detection.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._config = config or {}
        self._methods = self._config.get(
            "methods",
            ["zscore", "iqr", "mad", "rolling_zscore"],
        )
        self._zscore_threshold = self._config.get("zscore_threshold", 3.0)
        self._iqr_multiplier = self._config.get("iqr_multiplier", 1.5)
        self._mad_threshold = self._config.get("mad_threshold", 3.5)
        self._rolling_window = self._config.get("rolling_window", 20)
        self._rolling_zscore_threshold = self._config.get("rolling_zscore_threshold", 3.0)
        self._consensus_ratio = self._config.get("consensus_ratio", 0.5)

        # Rolling statistics buffers
        self._rolling_buffers: Dict[str, deque] = {}
        self._rolling_stats: Dict[str, Dict[str, float]] = {}

        # Detection history
        self._detection_history: List[OutlierReport] = []
        self._max_history = self._config.get("max_history", 10000)

        # ML models (lazy loaded)
        self._isolation_forest = None
        self._lof = None

    def detect_outliers(
        self,
        values: np.ndarray,
        method: Optional[str] = None,
    ) -> List[OutlierResult]:
        """Run outlier detection on a 1D array of values using specified method(s)."""
        methods = [method] if method else self._methods
        results = []

        for m in methods:
            try:
                if m == "zscore":
                    result = self._zscore_detection(values)
                elif m == "iqr":
                    result = self._iqr_detection(values)
                elif m == "mad":
                    result = self._mad_detection(values)
                elif m == "rolling_zscore":
                    result = self._rolling_zscore_detection(values)
                elif m == "isolation_forest":
                    result = self._isolation_forest_detection(values)
                elif m == "lof":
                    result = self._lof_detection(values)
                else:
                    continue
                results.append(result)
            except Exception as e:
                logger.warning(f"Outlier method {m} failed", extra={"error": str(e)})

        return results

    def check_value(
        self,
        value: float,
        symbol: str,
        field: str,
        recent_values: Optional[np.ndarray] = None,
    ) -> OutlierReport:
        """Check if a single value is an outlier given recent context."""
        if recent_values is None or len(recent_values) < 5:
            # Not enough data to determine
            return OutlierReport(
                timestamp=pd.Timestamp.now().isoformat(),
                symbol=symbol,
                field=field,
                value=value,
                results=[],
                consensus=False,
                severity="none",
            )

        results = self.detect_outliers(recent_values)

        # Check if current value is an outlier relative to the distribution
        mean = np.mean(recent_values)
        std = np.std(recent_values)
        if std > 0:
            current_z = abs(value - mean) / std
        else:
            current_z = 0.0

        # Determine consensus
        outlier_count = sum(1 for r in results if r.is_outlier)
        consensus = outlier_count / max(len(results), 1) >= self._consensus_ratio

        # Determine severity
        if consensus and current_z > 5:
            severity = "critical"
        elif consensus and current_z > 4:
            severity = "high"
        elif consensus:
            severity = "medium"
        elif outlier_count > 0:
            severity = "low"
        else:
            severity = "none"

        report = OutlierReport(
            timestamp=pd.Timestamp.now().isoformat(),
            symbol=symbol,
            field=field,
            value=value,
            results=results,
            consensus=consensus,
            severity=severity,
        )

        self._detection_history.append(report)
        if len(self._detection_history) > self._max_history:
            self._detection_history.pop(0)

        return report

    def detect_anomalies_dataframe(
        self,
        df: pd.DataFrame,
        value_columns: List[str],
        group_by: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Detect outliers across a DataFrame.
        Returns DataFrame with additional outlier flag columns.
        """
        result_df = df.copy()

        for col in value_columns:
            if col not in df.columns:
                continue

            if group_by and group_by in df.columns:
                # Group-wise detection
                outlier_flags = np.zeros(len(df), dtype=bool)
                for group_val in df[group_by].unique():
                    mask = df[group_by] == group_val
                    group_values = df.loc[mask, col].values
                    if len(group_values) > 5:
                        results = self.detect_outliers(group_values)
                        # Flag individual outliers
                        for i, idx in enumerate(df.index[mask]):
                            for r in results:
                                if r.is_outlier:
                                    outlier_flags[idx] = True
                                    break
                result_df[f"{col}_outlier"] = outlier_flags
            else:
                # Global detection
                values = df[col].values
                if len(values) > 5:
                    results = self.detect_outliers(values)
                    # Use the first method's result for flagging
                    if results:
                        # For simplicity, flag based on z-score
                        z_scores = np.abs((values - np.mean(values)) / max(np.std(values), 1e-10))
                        result_df[f"{col}_outlier"] = z_scores > self._zscore_threshold
                        result_df[f"{col}_zscore"] = z_scores

        return result_df

    def _zscore_detection(self, values: np.ndarray) -> OutlierResult:
        """Z-score based outlier detection."""
        mean = np.mean(values)
        std = np.std(values)
        if std == 0:
            return OutlierResult(
                is_outlier=False,
                score=0.0,
                method="zscore",
                threshold=self._zscore_threshold,
                details={"mean": float(mean), "std": 0.0},
            )

        z_scores = np.abs((values - mean) / std)
        max_z = float(np.max(z_scores))
        is_outlier = max_z > self._zscore_threshold

        return OutlierResult(
            is_outlier=is_outlier,
            score=max_z,
            method="zscore",
            threshold=self._zscore_threshold,
            details={
                "mean": float(mean),
                "std": float(std),
                "n_outliers": int(np.sum(z_scores > self._zscore_threshold)),
            },
        )

    def _iqr_detection(self, values: np.ndarray) -> OutlierResult:
        """IQR-based outlier detection (robust to non-normal distributions)."""
        q1 = np.percentile(values, 25)
        q3 = np.percentile(values, 75)
        iqr = q3 - q1

        lower_bound = q1 - self._iqr_multiplier * iqr
        upper_bound = q3 + self._iqr_multiplier * iqr

        outliers = (values < lower_bound) | (values > upper_bound)
        n_outliers = int(np.sum(outliers))

        # Score based on how far beyond bounds
        if n_outliers > 0:
            beyond_values = values[outliers]
            max_beyond = float(np.max(np.abs(beyond_values - np.where(
                beyond_values > upper_bound, upper_bound, lower_bound
            ))))
            score = max_beyond / max(iqr, 1e-10)
        else:
            score = 0.0

        return OutlierResult(
            is_outlier=n_outliers > 0,
            score=score,
            method="iqr",
            threshold=self._iqr_multiplier,
            details={
                "q1": float(q1),
                "q3": float(q3),
                "iqr": float(iqr),
                "lower_bound": float(lower_bound),
                "upper_bound": float(upper_bound),
                "n_outliers": n_outliers,
            },
        )

    def _mad_detection(self, values: np.ndarray) -> OutlierResult:
        """MAD (Median Absolute Deviation) based detection - highly robust."""
        median = np.median(values)
        mad = np.median(np.abs(values - median))
        if mad == 0:
            mad = np.mean(np.abs(values - median))
        if mad == 0:
            return OutlierResult(
                is_outlier=False,
                score=0.0,
                method="mad",
                threshold=self._mad_threshold,
                details={"median": float(median), "mad": 0.0},
            )

        modified_z_scores = 0.6745 * (values - median) / mad
        max_mz = float(np.max(np.abs(modified_z_scores)))
        is_outlier = max_mz > self._mad_threshold

        return OutlierResult(
            is_outlier=is_outlier,
            score=max_mz,
            method="mad",
            threshold=self._mad_threshold,
            details={
                "median": float(median),
                "mad": float(mad),
                "n_outliers": int(np.sum(np.abs(modified_z_scores) > self._mad_threshold)),
            },
        )

    def _rolling_zscore_detection(self, values: np.ndarray) -> OutlierResult:
        """Rolling window z-score detection for time-series data."""
        if len(values) < self._rolling_window:
            return OutlierResult(
                is_outlier=False,
                score=0.0,
                method="rolling_zscore",
                threshold=self._rolling_zscore_threshold,
                details={"error": "insufficient_data", "n": len(values)},
            )

        # Use expanding window for early values, rolling for later
        z_scores = np.zeros(len(values))
        for i in range(len(values)):
            if i < self._rolling_window:
                window = values[: i + 1]
            else:
                window = values[i - self._rolling_window + 1 : i + 1]

            mean = np.mean(window)
            std = np.std(window)
            if std > 0:
                z_scores[i] = abs(values[i] - mean) / std

        max_z = float(np.max(z_scores))
        is_outlier = max_z > self._rolling_zscore_threshold

        return OutlierResult(
            is_outlier=is_outlier,
            score=max_z,
            method="rolling_zscore",
            threshold=self._rolling_zscore_threshold,
            details={
                "window": self._rolling_window,
                "n_outliers": int(np.sum(z_scores > self._rolling_zscore_threshold)),
                "latest_zscore": float(z_scores[-1]),
            },
        )

    def _isolation_forest_detection(self, values: np.ndarray) -> OutlierResult:
        """Isolation Forest based outlier detection."""
        try:
            from sklearn.ensemble import IsolationForest

            X = values.reshape(-1, 1)
            if self._isolation_forest is None:
                self._isolation_forest = IsolationForest(
                    contamination=0.1,
                    random_state=42,
                    n_estimators=100,
                )
                self._isolation_forest.fit(X)

            predictions = self._isolation_forest.predict(X)
            scores = self._isolation_forest.score_samples(X)

            n_outliers = int(np.sum(predictions == -1))
            min_score = float(np.min(scores))

            return OutlierResult(
                is_outlier=n_outliers > 0,
                score=abs(min_score),
                method="isolation_forest",
                threshold=0.0,
                details={
                    "n_outliers": n_outliers,
                    "min_score": min_score,
                    "mean_score": float(np.mean(scores)),
                },
            )
        except ImportError:
            return OutlierResult(
                is_outlier=False,
                score=0.0,
                method="isolation_forest",
                threshold=0.0,
                details={"error": "sklearn not available"},
            )

    def _lof_detection(self, values: np.ndarray) -> OutlierResult:
        """Local Outlier Factor based detection."""
        try:
            from sklearn.neighbors import LocalOutlierFactor

            X = values.reshape(-1, 1)
            lof = LocalOutlierFactor(n_neighbors=min(20, len(values) - 1), contamination=0.1)
            predictions = lof.fit_predict(X)
            lof_scores = -lof.negative_outlier_factor_

            n_outliers = int(np.sum(predictions == -1))
            max_lof = float(np.max(lof_scores))

            return OutlierResult(
                is_outlier=n_outliers > 0,
                score=max_lof,
                method="lof",
                threshold=1.5,
                details={
                    "n_outliers": n_outliers,
                    "max_lof": max_lof,
                    "mean_lof": float(np.mean(lof_scores)),
                },
            )
        except ImportError:
            return OutlierResult(
                is_outlier=False,
                score=0.0,
                method="lof",
                threshold=0.0,
                details={"error": "sklearn not available"},
            )

    def update_rolling_stats(self, key: str, value: float):
        """Update rolling statistics for a given key."""
        if key not in self._rolling_buffers:
            self._rolling_buffers[key] = deque(maxlen=self._rolling_window)
            self._rolling_stats[key] = {"mean": value, "std": 0.0, "n": 0}

        buffer = self._rolling_buffers[key]
        buffer.append(value)

        if len(buffer) >= 2:
            arr = np.array(buffer)
            self._rolling_stats[key] = {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "n": len(arr),
            }

    def get_rolling_stats(self, key: str) -> Optional[Dict[str, float]]:
        """Get rolling statistics for a key."""
        return self._rolling_stats.get(key)

    def get_recent_detections(
        self,
        limit: int = 100,
        min_severity: str = "low",
    ) -> List[OutlierReport]:
        """Get recent outlier detection reports."""
        severity_order = {"none": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
        min_level = severity_order.get(min_severity, 0)

        filtered = [
            r for r in self._detection_history
            if severity_order.get(r.severity, 0) >= min_level
        ]
        return filtered[-limit:]

    def get_statistics(self) -> Dict[str, Any]:
        """Get outlier detection statistics."""
        severity_counts = {"none": 0, "low": 0, "medium": 0, "high": 0, "critical": 0}
        for report in self._detection_history:
            severity_counts[report.severity] = severity_counts.get(report.severity, 0) + 1

        return {
            "total_checks": len(self._detection_history),
            "severity_distribution": severity_counts,
            "methods_available": self._methods,
            "rolling_windows_tracked": len(self._rolling_buffers),
        }

    def reset(self):
        """Reset the outlier detector state."""
        self._rolling_buffers.clear()
        self._rolling_stats.clear()
        self._detection_history.clear()
        self._isolation_forest = None
        self._lof = None
        logger.info("Outlier detector reset")
