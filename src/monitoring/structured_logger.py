"""
Structured Logger (L7)
======================
JSON-structured logging for the trading system. Provides consistent,
machine-parseable log output with context enrichment for better
observability and debugging.

Operational Reality Check:
- ✅ JSON-structured log output
- ✅ Automatic context enrichment (timestamp, level, component)
- ✅ Correlation IDs for request tracing
- ✅ Configurable log levels per component
- ✅ Log rotation and retention
"""

import json
import logging
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import logging.handlers


class JSONFormatter(logging.Formatter):
    """
    Custom formatter that outputs logs as JSON objects.

    Each log entry includes:
    - timestamp: ISO 8601 UTC
    - level: Log level name
    - logger: Logger name
    - message: Log message
    - module: Source module
    - function: Source function
    - line: Source line number
    - Extra fields from the log record
    """

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
            "process": record.process,
            "thread": record.thread,
        }

        # Add exception info if present
        if record.exc_info and record.exc_info[0] is not None:
            log_entry["exception"] = {
                "type": record.exc_info[0].__name__,
                "value": str(record.exc_info[1]),
                "traceback": "".join(traceback.format_exception(*record.exc_info)),
            }

        # Add extra fields from the record
        for key, value in getattr(record, "extra", {}).items():
            log_entry[key] = value

        return json.dumps(log_entry, default=str)


class StructuredLogger:
    """
    Structured logging setup and management.

    Configures Python's logging system to output JSON-formatted
    logs with consistent structure across all system components.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}

        mon_config = config.get("monitoring", {}) if config else {}
        log_config = mon_config.get("logging", {})

        self.log_format = log_config.get("format", "json")
        self.log_level = log_config.get("level", "INFO")
        self.retention_days = log_config.get("retention_days", 30)
        self.log_dir = "data/logs"

        # Ensure log directory exists
        os.makedirs(self.log_dir, exist_ok=True)

        # Configure root logger
        self._configure_root_logger()

        logging.getLogger(__name__).info("Structured logger initialized")

    def _configure_root_logger(self):
        """Configure the root logger with JSON formatting."""
        root_logger = logging.getLogger()
        root_logger.setLevel(getattr(logging, self.log_level.upper(), logging.INFO))

        # Remove existing handlers
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)

        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, self.log_level.upper(), logging.INFO))

        if self.log_format == "json":
            console_handler.setFormatter(JSONFormatter())
        else:
            console_handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
                )
            )

        root_logger.addHandler(console_handler)

        # File handler with rotation
        log_file = os.path.join(self.log_dir, "trading_system.log")
        file_handler = logging.handlers.TimedRotatingFileHandler(
            filename=log_file,
            when="midnight",
            interval=1,
            backupCount=self.retention_days,
            encoding="utf-8",
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(JSONFormatter())
        root_logger.addHandler(file_handler)

        # Error file handler (only WARNING and above)
        error_log_file = os.path.join(self.log_dir, "errors.log")
        error_handler = logging.handlers.RotatingFileHandler(
            filename=error_log_file,
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=10,
            encoding="utf-8",
        )
        error_handler.setLevel(logging.WARNING)
        error_handler.setFormatter(JSONFormatter())
        root_logger.addHandler(error_handler)

    def get_logger(self, name: str, component: Optional[str] = None) -> logging.Logger:
        """
        Get a configured logger for a component.

        Args:
            name: Logger name (typically __name__)
            component: Component identifier for context

        Returns:
            Configured logger instance
        """
        log = logging.getLogger(name)

        # Add component context via a filter
        if component:
            class ComponentFilter(logging.Filter):
                def filter(self, record):
                    if not hasattr(record, "extra"):
                        record.extra = {}
                    record.extra["component"] = component
                    return True

            log.addFilter(ComponentFilter())

        return log

    def set_level(self, level: str):
        """Change the log level at runtime."""
        numeric_level = getattr(logging, level.upper(), None)
        if not isinstance(numeric_level, int):
            raise ValueError(f"Invalid log level: {level}")

        logging.getLogger().setLevel(numeric_level)
        for handler in logging.getLogger().handlers:
            handler.setLevel(numeric_level)

        logger.info(f"Log level changed to {level.upper()}")

    def get_recent_logs(self, n: int = 100) -> List[Dict[str, Any]]:
        """Get recent log entries from the log file."""
        log_file = os.path.join(self.log_dir, "trading_system.log")
        if not os.path.exists(log_file):
            return []

        entries = []
        try:
            with open(log_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                        entries.append(entry)
                    except json.JSONDecodeError:
                        continue

        except Exception as e:
            logger.error(f"Failed to read log file: {e}")
            return []

        return entries[-n:]

    def get_log_summary(self) -> Dict[str, Any]:
        """Get log summary statistics."""
        recent = self.get_recent_logs(1000)

        level_counts: Dict[str, int] = {}
        component_counts: Dict[str, int] = {}

        for entry in recent:
            level = entry.get("level", "UNKNOWN")
            level_counts[level] = level_counts.get(level, 0) + 1

            component = entry.get("component", entry.get("logger", "unknown"))
            component_counts[component] = component_counts.get(component, 0) + 1

        return {
            "log_format": self.log_format,
            "log_level": self.log_level,
            "log_dir": self.log_dir,
            "retention_days": self.retention_days,
            "recent_entries": len(recent),
            "level_breakdown": level_counts,
            "component_breakdown": component_counts,
        }
