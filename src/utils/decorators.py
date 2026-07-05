"""
Decorators
==========
Utility decorators for retry, timeout, circuit breaker, and logging.
"""

import asyncio
import functools
import logging
import time
from typing import Any, Callable, Optional, Type, Union

from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)


def retry_on_failure(
    max_attempts: int = 3,
    min_wait: float = 1.0,
    max_wait: float = 30.0,
    exceptions: tuple = (Exception,),
    reraise: bool = True,
):
    """
    Decorator that retries a function on failure with exponential backoff.
    
    Args:
        max_attempts: Maximum number of retry attempts
        min_wait: Minimum wait time between retries (seconds)
        max_wait: Maximum wait time between retries (seconds)
        exceptions: Tuple of exception types to catch
        reraise: Whether to re-raise the last exception after all retries fail
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        @retry(
            stop=stop_after_attempt(max_attempts),
            wait=wait_exponential(multiplier=min_wait, max=max_wait),
            retry=retry_if_exception_type(exceptions),
            reraise=reraise,
            before_sleep=before_sleep_log(logger, logging.WARNING),
        )
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)
        return wrapper
    return decorator


def timed(timeout_seconds: float):
    """
    Decorator that adds a timeout to a function.
    Raises TimeoutError if execution exceeds timeout_seconds.
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            import signal
            
            def handler(signum, frame):
                raise TimeoutError(f"Function '{func.__name__}' timed out after {timeout_seconds}s")
            
            # Set timeout (Unix only; Windows uses different mechanism)
            try:
                signal.signal(signal.SIGALRM, handler)
                signal.alarm(int(timeout_seconds))
                result = func(*args, **kwargs)
                signal.alarm(0)
                return result
            except AttributeError:
                # Windows fallback: just run without timeout
                return func(*args, **kwargs)
        
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            try:
                return await asyncio.wait_for(
                    func(*args, **kwargs),
                    timeout=timeout_seconds
                )
            except asyncio.TimeoutError:
                raise TimeoutError(f"Async function '{func.__name__}' timed out after {timeout_seconds}s")
        
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return wrapper
    return decorator


def log_execution(logger_obj: Optional[logging.Logger] = None, level: int = logging.INFO):
    """
    Decorator that logs function execution time and result.
    
    Args:
        logger_obj: Logger instance (uses module logger if None)
        level: Logging level
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            log = logger_obj or logger
            start = time.time()
            try:
                result = func(*args, **kwargs)
                elapsed = time.time() - start
                log.log(level, f"{func.__name__} completed in {elapsed:.3f}s")
                return result
            except Exception as e:
                elapsed = time.time() - start
                log.error(f"{func.__name__} failed after {elapsed:.3f}s: {e}")
                raise
        
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            log = logger_obj or logger
            start = time.time()
            try:
                result = await func(*args, **kwargs)
                elapsed = time.time() - start
                log.log(level, f"{func.__name__} completed in {elapsed:.3f}s")
                return result
            except Exception as e:
                elapsed = time.time() - start
                log.error(f"{func.__name__} failed after {elapsed:.3f}s: {e}")
                raise
        
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return wrapper
    return decorator


class CircuitBreaker:
    """
    Circuit breaker pattern implementation.
    
    States:
        CLOSED: Normal operation
        OPEN: Failing, rejecting requests
        HALF_OPEN: Testing if service recovered
    """
    
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        half_open_max_requests: int = 1,
    ):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.half_open_max_requests = half_open_max_requests
        
        self.state = "CLOSED"
        self.failure_count = 0
        self.last_failure_time = 0.0
        self.half_open_requests = 0
    
    def __call__(self, func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if self.state == "OPEN":
                if time.time() - self.last_failure_time >= self.recovery_timeout:
                    self.state = "HALF_OPEN"
                    self.half_open_requests = 0
                else:
                    raise CircuitBreakerOpenError(f"Circuit breaker is OPEN for {func.__name__}")
            
            if self.state == "HALF_OPEN":
                if self.half_open_requests >= self.half_open_max_requests:
                    raise CircuitBreakerOpenError(f"Circuit breaker is HALF_OPEN (max requests reached) for {func.__name__}")
                self.half_open_requests += 1
            
            try:
                result = func(*args, **kwargs)
                self._on_success()
                return result
            except Exception as e:
                self._on_failure()
                raise
        
        return wrapper
    
    def _on_success(self):
        """Reset on success."""
        self.state = "CLOSED"
        self.failure_count = 0
        self.half_open_requests = 0
    
    def _on_failure(self):
        """Track failure and potentially open circuit."""
        self.failure_count += 1
        self.last_failure_time = time.time()
        
        if self.failure_count >= self.failure_threshold:
            self.state = "OPEN"


class CircuitBreakerOpenError(Exception):
    """Raised when circuit breaker is open."""
    pass


def circuit_breaker(
    failure_threshold: int = 5,
    recovery_timeout: float = 30.0,
    half_open_max_requests: int = 1,
):
    """
    Decorator that wraps a function with a circuit breaker.
    
    Args:
        failure_threshold: Number of failures before opening circuit
        recovery_timeout: Seconds before attempting half-open state
        half_open_max_requests: Max requests allowed in half-open state
    """
    breaker = CircuitBreaker(failure_threshold, recovery_timeout, half_open_max_requests)
    return breaker
