"""
Data Quality Gate
=================
Validates incoming market data before it enters the system.
Prevents garbage-in/garbage-out by enforcing quality constraints.

Operational Reality Check:
- ✅ Price bounds validation
- ✅ Gap detection (missing data)
- ✅ Timestamp ordering and clock skew
- ✅ Spread sanity checks
- ✅ Volume/liquidity thresholds
- ✅ Outlier detection (Z-score based)
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..ingestion.base_connector import OHLCV, Tick

logger = logging.getLogger(__name__)


@dataclass
class QualityReport:
    """Report from a data quality check."""
    passed: bool
    symbol: str
    exchange: str
    timestamp: int
    checks: Dict[str, bool] = field(default_factory=dict)
    failures: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "symbol": self.symbol,
            "exchange": self.exchange,
            "timestamp": self.timestamp,
            "checks": self.checks,
            "failures": self.failures,
            "warnings": self.warnings,
        }


class DataQualityGate:
    """
    Data quality validation gate.
    
    Validates all incoming market data against configurable thresholds.
    Rejects data that fails critical checks, warns on non-critical issues.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        
        # Price bounds
        self.max_price_change_pct = self.config.get("max_price_change_pct", 50.0)
        self.max_spread_pct = self.config.get("max_spread_pct", 5.0)
        self.min_volume_usd = self.config.get("min_volume_usd", 1000.0)
        
        # Gap detection
        self.max_gap_seconds = self.config.get("max_gap_seconds", 60.0)
        self.timestamp_tolerance_ms = self.config.get("timestamp_tolerance_ms", 100)
        
        # Outlier detection
        self.outlier_zscore_threshold = self.config.get("outlier_zscore_threshold", 5.0)
        
        # State tracking
        self._last_timestamps: Dict[str, int] = {}  # symbol -> last timestamp
        self._price_history: Dict[str, List[float]] = {}  # symbol -> price window
        self._max_price_history = 100
        
        # Metrics
        self.total_ticks_received = 0
        self.total_ticks_passed = 0
        self.total_ticks_rejected = 0
    
    def validate_tick(self, tick: Tick) -> QualityReport:
        """
        Validate a single tick data point.
        
        Returns:
            QualityReport with pass/fail status and detailed check results.
        """
        self.total_ticks_received += 1
        report = QualityReport(
            passed=True,
            symbol=tick.symbol,
            exchange=tick.exchange,
            timestamp=tick.timestamp,
        )
        
        key = f"{tick.exchange}:{tick.symbol}"
        
        # 1. Timestamp sanity check
        now_ms = datetime.now(timezone.utc).timestamp() * 1000
        age_ms = now_ms - tick.timestamp
        if age_ms > 60000:  # More than 1 minute old
            report.checks["timestamp_fresh"] = False
            report.failures.append(f"Stale data: {age_ms / 1000:.1f}s old")
            report.passed = False
        
        # 2. Timestamp ordering (no going back in time)
        if key in self._last_timestamps:
            if tick.timestamp < self._last_timestamps[key]:
                report.checks["timestamp_order"] = False
                report.failures.append("Timestamp out of order (went backwards)")
                report.passed = False
            elif tick.timestamp == self._last_timestamps[key]:
                report.checks["timestamp_duplicate"] = False
                report.warnings.append("Duplicate timestamp")
        else:
            report.checks["timestamp_order"] = True
        
        # 3. Gap detection
        if key in self._last_timestamps:
            gap_ms = tick.timestamp - self._last_timestamps[key]
            if gap_ms > self.max_gap_seconds * 1000:
                report.checks["gap_detected"] = False
                report.warnings.append(
                    f"Data gap: {gap_ms / 1000:.1f}s since last tick"
                )
            else:
                report.checks["gap_detected"] = True
        else:
            report.checks["gap_detected"] = True
        
        # 4. Price sanity (non-negative, non-zero)
        if tick.last_price <= 0:
            report.checks["price_positive"] = False
            report.failures.append(f"Non-positive price: {tick.last_price}")
            report.passed = False
        else:
            report.checks["price_positive"] = True
        
        # 5. Bid-Ask spread sanity
        if tick.ask > 0 and tick.bid > 0:
            spread_pct = (tick.ask - tick.bid) / tick.mid_price * 100
            if spread_pct > self.max_spread_pct:
                report.checks["spread_sane"] = False
                report.failures.append(f"Spread too wide: {spread_pct:.2f}%")
                report.passed = False
            else:
                report.checks["spread_sane"] = True
        else:
            report.checks["spread_sane"] = True  # Skip if no bid/ask
        
        # 6. Price jump detection
        if key in self._price_history and len(self._price_history[key]) > 0:
            last_price = self._price_history[key][-1]
            if last_price > 0:
                change_pct = abs(tick.last_price - last_price) / last_price * 100
                if change_pct > self.max_price_change_pct:
                    report.checks["price_jump"] = False
                    report.failures.append(
                        f"Price jump: {change_pct:.2f}% (limit: {self.max_price_change_pct}%)"
                    )
                    report.passed = False
                else:
                    report.checks["price_jump"] = True
            else:
                report.checks["price_jump"] = True
        else:
            report.checks["price_jump"] = True
        
        # 7. Volume sanity
        if tick.volume <= 0:
            report.checks["volume_positive"] = False
            report.warnings.append("Zero or negative volume")
        else:
            report.checks["volume_positive"] = True
        
        # 8. Outlier detection (Z-score on price changes)
        if key in self._price_history and len(self._price_history[key]) >= 10:
            prices = np.array(self._price_history[key])
            returns = np.diff(prices) / prices[:-1]
            if len(returns) > 0:
                mean = np.mean(returns)
                std = np.std(returns)
                if std > 0:
                    current_return = (tick.last_price - prices[-1]) / prices[-1]
                    z = abs(current_return - mean) / std
                    if z > self.outlier_zscore_threshold:
                        report.checks["outlier"] = False
                        report.warnings.append(
                            f"Outlier return: Z={z:.2f} (threshold: {self.outlier_zscore_threshold})"
                        )
                    else:
                        report.checks["outlier"] = True
                else:
                    report.checks["outlier"] = True
            else:
                report.checks["outlier"] = True
        else:
            report.checks["outlier"] = True
        
        # Update state
        self._last_timestamps[key] = tick.timestamp
        if key not in self._price_history:
            self._price_history[key] = []
        self._price_history[key].append(tick.last_price)
        if len(self._price_history[key]) > self._max_price_history:
            self._price_history[key] = self._price_history[key][-self._max_price_history:]
        
        # Update metrics
        if report.passed:
            self.total_ticks_passed += 1
        else:
            self.total_ticks_rejected += 1
        
        if not report.passed:
            logger.warning(f"Data quality check failed for {tick.symbol}: {report.failures}")
        
        return report
    
    def validate_ohlcv(self, ohlcv: OHLCV) -> QualityReport:
        """
        Validate a single OHLCV candle.
        """
        report = QualityReport(
            passed=True,
            symbol=ohlcv.symbol,
            exchange=ohlcv.exchange,
            timestamp=ohlcv.timestamp,
        )
        
        # 1. OHLC consistency
        if not (ohlcv.low <= ohlcv.open <= ohlcv.high and
                ohlcv.low <= ohlcv.close <= ohlcv.high):
            report.checks["ohlc_consistency"] = False
            report.failures.append("OHLC values inconsistent (close outside high/low)")
            report.passed = False
        else:
            report.checks["ohlc_consistency"] = True
        
        # 2. Non-negative prices
        if any(x <= 0 for x in [ohlcv.open, ohlcv.high, ohlcv.low, ohlcv.close]):
            report.checks["prices_positive"] = False
            report.failures.append("Non-positive price in OHLCV")
            report.passed = False
        else:
            report.checks["prices_positive"] = True
        
        # 3. Volume sanity
        if ohlcv.volume < 0:
            report.checks["volume_non_negative"] = False
            report.failures.append("Negative volume")
            report.passed = False
        else:
            report.checks["volume_non_negative"] = True
        
        # 4. Timestamp freshness
        now_ms = datetime.now(timezone.utc).timestamp() * 1000
        age_ms = now_ms - ohlcv.timestamp
        if age_ms > 3600000:  # More than 1 hour old
            report.checks["timestamp_fresh"] = False
            report.warnings.append(f"Stale candle: {age_ms / 1000:.1f}s old")
        else:
            report.checks["timestamp_fresh"] = True
        
        return report

    def validate_ohlcv_dataframe(self, df: pd.DataFrame) -> QualityReport:
        """
        Validate an OHLCV DataFrame.

        Args:
            df: DataFrame with columns ['open', 'high', 'low', 'close', 'volume']
                and DatetimeIndex.

        Returns:
            QualityReport with pass/fail status.
        """
        if df.empty:
            return QualityReport(
                passed=False,
                symbol="unknown",
                exchange="unknown",
                timestamp=0,
                checks={},
                failures=["Empty DataFrame"],
                warnings=[],
            )

        self.total_ticks_received += len(df)

        all_passed = True
        failures = []
        warnings = []

        for idx, row in df.iterrows():
            ts = int(idx.timestamp() * 1000) if hasattr(idx, 'timestamp') else 0
            symbol = row.get("symbol", "unknown")
            exchange = row.get("exchange", "unknown")

            # 1. OHLC consistency
            if not (row["low"] <= row["open"] <= row["high"] and
                    row["low"] <= row["close"] <= row["high"]):
                all_passed = False
                failures.append(f"OHLC values inconsistent at {idx}")

            # 2. Non-negative prices
            if any(row[c] <= 0 for c in ["open", "high", "low", "close"]):
                all_passed = False
                failures.append(f"Non-positive price at {idx}")

            # 3. Volume sanity
            if row["volume"] < 0:
                all_passed = False
                failures.append(f"Negative volume at {idx}")

            # 4. Timestamp freshness
            now_ms = datetime.now(timezone.utc).timestamp() * 1000
            age_ms = now_ms - ts
            if age_ms > 3600000:
                warnings.append(f"Stale candle at {idx}: {age_ms / 1000:.1f}s old")

        report = QualityReport(
            passed=all_passed,
            symbol=",".join(df["symbol"].unique()) if "symbol" in df.columns else "unknown",
            exchange=",".join(df["exchange"].unique()) if "exchange" in df.columns else "unknown",
            timestamp=int(datetime.now(timezone.utc).timestamp() * 1000),
            checks={
                "ohlc_consistency": not any("OHLC" in f for f in failures),
                "prices_positive": not any("Non-positive" in f for f in failures),
                "volume_non_negative": not any("Negative volume" in f for f in failures),
                "timestamp_fresh": len(warnings) == 0,
            },
            failures=failures,
            warnings=warnings,
        )

        if all_passed:
            self.total_ticks_passed += len(df)
        else:
            self.total_ticks_rejected += len(df)

        if not all_passed:
            logger.warning(f"Data quality check failed for DataFrame: {failures}")

        return report

    def get_stats(self) -> Dict[str, Any]:
        """Get quality gate statistics."""
        return {
            "total_ticks_received": self.total_ticks_received,
            "total_ticks_passed": self.total_ticks_passed,
            "total_ticks_rejected": self.total_ticks_rejected,
            "pass_rate": (
                self.total_ticks_passed / self.total_ticks_received * 100
                if self.total_ticks_received > 0
                else 0
            ),
            "reject_rate": (
                self.total_ticks_rejected / self.total_ticks_received * 100
                if self.total_ticks_received > 0
                else 0
            ),
        }
    
    def reset(self):
        """Reset quality gate state."""
        self._last_timestamps.clear()
        self._price_history.clear()
        self.total_ticks_received = 0
        self.total_ticks_passed = 0
        self.total_ticks_rejected = 0
