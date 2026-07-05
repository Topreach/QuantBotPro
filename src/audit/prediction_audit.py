"""
Prediction Audit Database

Provides full traceability for every prediction made by the system.
Supports debugging, research, and regulatory compliance by storing
all prediction inputs, outputs, and outcomes in a queryable format.
"""

from __future__ import annotations

import json
import time
import logging
import os
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime, timezone
from collections import defaultdict

logger = logging.getLogger(__name__)


@dataclass
class AuditRecord:
    """Complete record of a single prediction."""
    # Identification
    prediction_id: str
    timestamp: float
    symbol: str
    
    # Input state
    features_snapshot: Dict[str, float] = field(default_factory=dict)
    regime: Optional[str] = None
    sentiment: Optional[Dict[str, Any]] = None
    
    # Strategy outputs
    strategy_signals: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    strategy_weights: Dict[str, float] = field(default_factory=dict)
    
    # Ensemble output
    ensemble_action: Optional[str] = None
    ensemble_probability_up: Optional[float] = None
    ensemble_confidence: Optional[float] = None
    ensemble_confidence_score: Optional[float] = None
    
    # Meta-learner output
    meta_probability_up: Optional[float] = None
    meta_weight: Optional[float] = None
    meta_confidence: Optional[float] = None
    
    # Final decision
    final_action: Optional[str] = None
    final_probability: Optional[float] = None
    
    # Actual outcome (filled later)
    actual_return: Optional[float] = None
    actual_direction: Optional[int] = None  # 1 for up, -1 for down, 0 for flat
    was_correct: Optional[bool] = None
    pnl: Optional[float] = None
    
    # Error analysis
    error_type: Optional[str] = None
    error_severity: Optional[float] = None
    error_factors: List[str] = field(default_factory=list)
    
    # Model version
    model_version: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=str)


@dataclass
class AuditQuery:
    """Query parameters for filtering audit records."""
    symbol: Optional[str] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    regime: Optional[str] = None
    error_type: Optional[str] = None
    was_correct: Optional[bool] = None
    min_confidence: Optional[float] = None
    limit: int = 1000
    offset: int = 0


class PredictionAudit:
    """
    Prediction audit database with JSONL storage.
    
    Stores every prediction with full context for later analysis.
    Supports filtering by symbol, time range, regime, error type, etc.
    """
    
    def __init__(self, storage_path: Optional[str] = None):
        self._storage_path = storage_path or os.path.join(
            os.path.dirname(__file__), "..", "..", "data", "audit"
        )
        self._records: Dict[str, AuditRecord] = {}  # prediction_id -> record
        self._by_symbol: Dict[str, List[str]] = defaultdict(list)
        self._by_regime: Dict[str, List[str]] = defaultdict(list)
        self._by_error: Dict[str, List[str]] = defaultdict(list)
        self._max_memory_records: int = 10000
        self._ensure_storage()
    
    def _ensure_storage(self) -> None:
        """Ensure the storage directory exists."""
        os.makedirs(self._storage_path, exist_ok=True)
    
    def _get_storage_file(self, date_str: Optional[str] = None) -> str:
        """Get the storage file path for a given date."""
        if date_str is None:
            date_str = datetime.now(timezone.utc).strftime("%Y%m%d")
        return os.path.join(self._storage_path, f"predictions_{date_str}.jsonl")
    
    def record_prediction(self, record: AuditRecord) -> None:
        """
        Record a prediction in the audit database.
        
        Args:
            record: Complete audit record for the prediction
        """
        pid = record.prediction_id
        self._records[pid] = record
        
        # Update indices
        self._by_symbol[record.symbol].append(pid)
        if record.regime:
            self._by_regime[record.regime].append(pid)
        if record.error_type:
            self._by_error[record.error_type].append(pid)
        
        # Trim memory if needed
        if len(self._records) > self._max_memory_records:
            self._trim_memory()
        
        # Persist to disk
        self._persist_record(record)
    
    def _persist_record(self, record: AuditRecord) -> None:
        """Write a single record to the JSONL file."""
        try:
            date_str = datetime.fromtimestamp(
                record.timestamp, tz=timezone.utc
            ).strftime("%Y%m%d")
            filepath = self._get_storage_file(date_str)
            with open(filepath, "a", encoding="utf-8") as f:
                f.write(record.to_json() + "\n")
        except Exception as e:
            logger.error(f"Failed to persist audit record: {e}")
    
    def update_outcome(
        self,
        prediction_id: str,
        actual_return: float,
        pnl: Optional[float] = None,
        error_type: Optional[str] = None,
        error_severity: Optional[float] = None,
        error_factors: Optional[List[str]] = None,
    ) -> None:
        """
        Update a prediction record with actual outcome.
        
        Args:
            prediction_id: ID of the prediction to update
            actual_return: Actual return realized
            pnl: Profit/loss if available
            error_type: Classification of prediction error
            error_severity: Severity of the error (0-1)
            error_factors: Contributing factors
        """
        record = self._records.get(prediction_id)
        if record is None:
            logger.warning(f"Prediction {prediction_id} not found in audit")
            return
        
        record.actual_return = actual_return
        record.actual_direction = 1 if actual_return > 0 else (-1 if actual_return < 0 else 0)
        record.pnl = pnl
        record.error_type = error_type
        record.error_severity = error_severity
        record.error_factors = error_factors or []
        
        # Determine if prediction was correct
        if record.final_action == "BUY" and record.actual_direction == 1:
            record.was_correct = True
        elif record.final_action == "SELL" and record.actual_direction == -1:
            record.was_correct = True
        elif record.final_action == "HOLD" and record.actual_direction == 0:
            record.was_correct = True
        else:
            record.was_correct = False
        
        # Update error index
        if error_type:
            self._by_error[error_type].append(prediction_id)
    
    def query(self, query: AuditQuery) -> List[AuditRecord]:
        """
        Query audit records with filters.
        
        Args:
            query: Query parameters for filtering
        
        Returns:
            List of matching AuditRecord objects
        """
        results = list(self._records.values())
        
        if query.symbol:
            pids = set(self._by_symbol.get(query.symbol, []))
            results = [r for r in results if r.prediction_id in pids]
        
        if query.start_time:
            results = [r for r in results if r.timestamp >= query.start_time]
        
        if query.end_time:
            results = [r for r in results if r.timestamp <= query.end_time]
        
        if query.regime:
            pids = set(self._by_regime.get(query.regime, []))
            results = [r for r in results if r.prediction_id in pids]
        
        if query.error_type:
            pids = set(self._by_error.get(query.error_type, []))
            results = [r for r in results if r.prediction_id in pids]
        
        if query.was_correct is not None:
            results = [r for r in results if r.was_correct == query.was_correct]
        
        if query.min_confidence is not None:
            results = [
                r for r in results
                if (r.ensemble_confidence_score or 0) >= query.min_confidence
            ]
        
        # Sort by timestamp descending
        results.sort(key=lambda r: r.timestamp, reverse=True)
        
        # Apply pagination
        results = results[query.offset:query.offset + query.limit]
        
        return results
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get aggregate statistics from the audit database."""
        if not self._records:
            return {"total_predictions": 0}
        
        records = list(self._records.values())
        total = len(records)
        with_outcomes = [r for r in records if r.was_correct is not None]
        correct = sum(1 for r in with_outcomes if r.was_correct)
        
        # Error breakdown
        error_counts: Dict[str, int] = defaultdict(int)
        for r in records:
            if r.error_type:
                error_counts[r.error_type] += 1
        
        # Per-symbol stats
        symbol_stats: Dict[str, Dict[str, Any]] = {}
        for symbol, pids in self._by_symbol.items():
            sym_records = [self._records[pid] for pid in pids if pid in self._records]
            sym_with_outcomes = [r for r in sym_records if r.was_correct is not None]
            sym_correct = sum(1 for r in sym_with_outcomes if r.was_correct)
            symbol_stats[symbol] = {
                "total": len(sym_records),
                "with_outcomes": len(sym_with_outcomes),
                "correct": sym_correct,
                "accuracy": sym_correct / len(sym_with_outcomes) if sym_with_outcomes else None,
            }
        
        return {
            "total_predictions": total,
            "with_outcomes": len(with_outcomes),
            "correct": correct,
            "accuracy": correct / len(with_outcomes) if with_outcomes else None,
            "error_breakdown": dict(error_counts),
            "per_symbol": symbol_stats,
            "regimes_tracked": list(self._by_regime.keys()),
            "error_types_tracked": list(self._by_error.keys()),
        }
    
    def _trim_memory(self) -> None:
        """Remove oldest records from memory to stay within limit."""
        overflow = len(self._records) - self._max_memory_records
        if overflow <= 0:
            return
        
        # Sort by timestamp and remove oldest
        sorted_pids = sorted(
            self._records.keys(),
            key=lambda pid: self._records[pid].timestamp
        )
        for pid in sorted_pids[:overflow]:
            record = self._records.pop(pid, None)
            if record:
                # Clean indices
                if record.symbol in self._by_symbol:
                    self._by_symbol[record.symbol] = [
                        p for p in self._by_symbol[record.symbol] if p != pid
                    ]
                if record.regime and record.regime in self._by_regime:
                    self._by_regime[record.regime] = [
                        p for p in self._by_regime[record.regime] if p != pid
                    ]
    
    def get_status(self) -> Dict[str, Any]:
        return {
            "storage_path": self._storage_path,
            "memory_records": len(self._records),
            "symbols_tracked": len(self._by_symbol),
            "regimes_tracked": len(self._by_regime),
            "error_types_tracked": len(self._by_error),
            "statistics": self.get_statistics(),
        }
    
    def reset(self) -> None:
        self._records.clear()
        self._by_symbol.clear()
        self._by_regime.clear()
        self._by_error.clear()
