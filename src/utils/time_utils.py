"""
Time Utilities
==============
Time-related helpers for the trading system.
"""

import time
from datetime import datetime, timedelta, timezone
from typing import Optional, Union
import pandas as pd


# Constants
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
TRADING_DAYS_PER_YEAR = 252
TRADING_HOURS_PER_DAY = 24
MINUTES_PER_YEAR = TRADING_DAYS_PER_YEAR * TRADING_HOURS_PER_DAY * 60


def now_utc() -> datetime:
    """Get current UTC datetime."""
    return datetime.now(timezone.utc)


def timestamp_ms() -> int:
    """Get current timestamp in milliseconds."""
    return int(time.time() * 1000)


def timestamp_ns() -> int:
    """Get current timestamp in nanoseconds."""
    return int(time.time() * 1_000_000_000)


def to_timestamp(dt: Optional[datetime] = None) -> float:
    """Convert datetime to Unix timestamp (seconds)."""
    if dt is None:
        dt = now_utc()
    return dt.timestamp()


def from_timestamp(ts: Union[int, float]) -> datetime:
    """Convert Unix timestamp to UTC datetime."""
    return datetime.fromtimestamp(ts, tz=timezone.utc)


def to_timestamp_ms(dt: Optional[datetime] = None) -> int:
    """Convert datetime to Unix timestamp (milliseconds)."""
    return int(to_timestamp(dt) * 1000)


def from_timestamp_ms(ts: int) -> datetime:
    """Convert Unix timestamp (milliseconds) to UTC datetime."""
    return from_timestamp(ts / 1000)


def floor_to_minute(dt: datetime, minutes: int = 1) -> datetime:
    """Floor datetime to nearest minute interval."""
    timestamp = dt.timestamp()
    interval_seconds = minutes * 60
    floored = (timestamp // interval_seconds) * interval_seconds
    return from_timestamp(floored)


def floor_to_hour(dt: datetime, hours: int = 1) -> datetime:
    """Floor datetime to nearest hour interval."""
    timestamp = dt.timestamp()
    interval_seconds = hours * 3600
    floored = (timestamp // interval_seconds) * interval_seconds
    return from_timestamp(floored)


def floor_to_day(dt: datetime) -> datetime:
    """Floor datetime to start of day."""
    return dt.replace(hour=0, minute=0, second=0, microsecond=0)


def is_market_open(symbol: str, dt: Optional[datetime] = None) -> bool:
    """
    Check if market is open for the given symbol.
    Crypto markets are 24/7, but this can be extended for traditional markets.
    """
    return True  # Crypto trades 24/7


def time_since(dt: datetime) -> timedelta:
    """Get time elapsed since given datetime."""
    return now_utc() - dt


def time_until(dt: datetime) -> timedelta:
    """Get time until given datetime."""
    return dt - now_utc()


def format_duration(seconds: float) -> str:
    """Format duration in human-readable string."""
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    elif seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds / 60:.1f}m"
    elif seconds < 86400:
        return f"{seconds / 3600:.1f}h"
    else:
        return f"{seconds / 86400:.1f}d"


def get_trading_session() -> str:
    """
    Get current trading session based on UTC time.
    Returns: 'asia', 'europe', 'americas', or 'overlap'
    """
    hour = now_utc().hour
    
    if 0 <= hour < 8:
        return "asia"
    elif 8 <= hour < 13:
        return "europe"
    elif 13 <= hour < 17:
        return "overlap"  # Europe + Americas overlap
    elif 17 <= hour < 24:
        return "americas"
    return "asia"


def get_timeframe_seconds(timeframe: str) -> int:
    """Convert timeframe string to seconds."""
    unit = timeframe[-1]
    value = int(timeframe[:-1])
    
    if unit == "m":
        return value * 60
    elif unit == "h":
        return value * 3600
    elif unit == "d":
        return value * 86400
    elif unit == "w":
        return value * 604800
    else:
        raise ValueError(f"Unknown timeframe unit: {unit}")


def align_timestamp(ts: int, timeframe: str) -> int:
    """Align timestamp to timeframe boundary."""
    interval = get_timeframe_seconds(timeframe) * 1000  # Convert to ms
    return (ts // interval) * interval


def get_date_range(
    start: Union[str, datetime],
    end: Union[str, datetime],
    freq: str = "1d"
) -> pd.DatetimeIndex:
    """Get a range of dates."""
    if isinstance(start, str):
        start = pd.Timestamp(start)
    if isinstance(end, str):
        end = pd.Timestamp(end)
    return pd.date_range(start=start, end=end, freq=freq)
