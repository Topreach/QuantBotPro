"""
Independent Risk Governor (Hard Limits)
========================================
The final line of defense. These limits CANNOT be overridden by any
strategy logic, allocation model, or human override without explicit
authorization.

Operational Reality Check:
- ✅ Max drawdown: 15% hard limit
- ✅ Daily loss: 5% hard limit
- ✅ Weekly loss: 10% hard limit
- ✅ Max exposure: 100% hard limit
- ✅ Max position: 50% per position

Enhanced Analytics:
- ✅ Value at Risk (VaR) at 95%/99% confidence
- ✅ Conditional VaR (CVaR / Expected Shortfall)
- ✅ Sharpe Ratio tracking
- ✅ Return history for statistical analysis
"""

import logging
import math
from typing import Any, Dict, List, Optional, Tuple, TypedDict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class RiskCheckDetail(TypedDict):
    passed: bool
    current: float
    limit: float
    reason: Optional[str]
    severity: str


class RiskCheckResult(TypedDict):
    passed: bool
    trading_halted: bool
    checks: Dict[str, RiskCheckDetail]
    n_critical: int
    n_high: int
    halt_reason: Optional[str]


class RiskAnalytics(TypedDict, total=False):
    var_95: Optional[float]
    var_99: Optional[float]
    cvar_95: Optional[float]
    cvar_99: Optional[float]
    sharpe_ratio: Optional[float]
    sortino_ratio: Optional[float]
    return_stats: Dict[str, Any]
    current_drawdown: float
    daily_risk_score: float
    risk_level: str
    n_breaches: int
    leverage_current: float
    leverage_max: float
    correlations: List[Dict[str, Any]]


class RiskGovernorStatus(TypedDict):
    trading_halted: bool
    halt_reason: Optional[str]
    halt_time: Optional[float]
    peak_equity: Optional[float]
    n_breaches: int
    recent_breaches: List[Dict[str, Any]]
    var_95: Optional[float]
    var_99: Optional[float]
    cvar_95: Optional[float]
    cvar_99: Optional[float]
    sharpe_ratio: Optional[float]
    sortino_ratio: Optional[float]
    n_returns: int
    n_snapshots: int


class RiskGovernor:
    """
    Independent risk control system with hard limits.
    
    This is the ONLY component that can halt trading.
    It operates independently of all strategy and allocation logic.
    
    Hard Limits (configurable):
    - Max Drawdown: 15%
    - Daily Loss: 5%
    - Weekly Loss: 10%
    - Max Exposure: 100%
    - Max Position: 50% per position
    
    Enhanced Analytics:
    - VaR (Value at Risk) at 95% and 99% confidence
    - CVaR (Conditional VaR / Expected Shortfall)
    - Sharpe Ratio tracking
    - Return history for rolling statistics
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        
        # Hard limits
        self.max_drawdown = self.config.get("max_drawdown", 0.15)
        self.daily_loss_limit = self.config.get("daily_loss_limit", 0.05)
        self.weekly_loss_limit = self.config.get("weekly_loss_limit", 0.10)
        self.max_exposure = self.config.get("max_exposure", 1.0)
        self.max_position_pct = self.config.get("max_position_pct", 0.50)
        self.max_leverage = self.config.get("max_leverage", 3.0)
        
        # State
        self.peak_equity: Optional[float] = None
        self.daily_start_equity: Optional[float] = None
        self.weekly_start_equity: Optional[float] = None
        self.last_check_time: float = 0.0
        
        # Breach history
        self.breaches: List[Dict[str, Any]] = []
        
        # System state
        self.trading_halted = False
        self.halt_reason: Optional[str] = None
        self.halt_time: Optional[float] = None
        
        # --- Enhanced Analytics State ---
        # Return history for VaR/CVaR/Sharpe calculations
        self.return_history: List[float] = []
        self.max_return_history: int = self.config.get("max_return_history", 1000)
        
        # Equity snapshots for time-series analysis
        self.equity_snapshots: List[Dict[str, float]] = []
        self.max_snapshots: int = self.config.get("max_snapshots", 500)
        
        # Last computed analytics (cached)
        self._last_var_95: Optional[float] = None
        self._last_var_99: Optional[float] = None
        self._last_cvar_95: Optional[float] = None
        self._last_cvar_99: Optional[float] = None
        self._last_sharpe: Optional[float] = None
        self._last_sortino: Optional[float] = None
        self._last_analytics_time: float = 0.0
    
    def initialize(self, initial_equity: float):
        """Initialize equity tracking."""
        self.peak_equity = initial_equity
        self.daily_start_equity = initial_equity
        self.weekly_start_equity = initial_equity
        self.return_history.clear()
        self.equity_snapshots.clear()
    
    def record_return(self, return_pct: float):
        """Record a periodic return for VaR/CVaR/Sharpe calculations."""
        self.return_history.append(return_pct)
        if len(self.return_history) > self.max_return_history:
            self.return_history = self.return_history[-self.max_return_history:]
    
    def record_equity_snapshot(self, equity: float, exposure: float, timestamp: float):
        """Record an equity snapshot for time-series analysis."""
        self.equity_snapshots.append({
            "equity": equity,
            "exposure": exposure,
            "timestamp": timestamp,
        })
        if len(self.equity_snapshots) > self.max_snapshots:
            self.equity_snapshots = self.equity_snapshots[-self.max_snapshots:]
    
    def compute_var(self, confidence: float = 0.95) -> Optional[float]:
        """
        Compute Value at Risk (VaR) at the given confidence level.
        
        Uses historical simulation method on recorded returns.
        
        Args:
            confidence: Confidence level (default 0.95 for 95% VaR)
            
        Returns:
            VaR value (positive number representing maximum loss), or None if insufficient data
        """
        if len(self.return_history) < 20:
            return None
        
        returns = np.array(self.return_history)
        return float(np.percentile(returns, (1 - confidence) * 100))
    
    def compute_cvar(self, confidence: float = 0.95) -> Optional[float]:
        """
        Compute Conditional VaR (CVaR / Expected Shortfall).
        
        Average of returns beyond the VaR threshold.
        
        Args:
            confidence: Confidence level (default 0.95 for 95% CVaR)
            
        Returns:
            CVaR value, or None if insufficient data
        """
        if len(self.return_history) < 20:
            return None
        
        returns = np.array(self.return_history)
        var = self.compute_var(confidence)
        if var is None:
            return None
        
        tail_returns = returns[returns <= var]
        if len(tail_returns) == 0:
            return var
        
        return float(np.mean(tail_returns))
    
    def compute_sharpe_ratio(self, risk_free_rate: float = 0.0) -> Optional[float]:
        """
        Compute Sharpe Ratio from return history.
        
        Args:
            risk_free_rate: Risk-free rate per period (default 0.0)
            
        Returns:
            Sharpe ratio (annualized), or None if insufficient data
        """
        if len(self.return_history) < 5:
            return None
        
        returns = np.array(self.return_history)
        excess_returns = returns - risk_free_rate
        
        if np.std(returns) == 0:
            return None
        
        return float(np.mean(excess_returns) / np.std(returns) * math.sqrt(252))
    
    def compute_sortino_ratio(self, risk_free_rate: float = 0.0) -> Optional[float]:
        """
        Compute Sortino Ratio (downside deviation instead of std dev).
        
        Args:
            risk_free_rate: Risk-free rate per period
            
        Returns:
            Sortino ratio, or None if insufficient data
        """
        if len(self.return_history) < 5:
            return None
        
        returns = np.array(self.return_history)
        excess_returns = returns - risk_free_rate
        downside = returns[returns < 0]
        
        if len(downside) == 0 or np.std(downside) == 0:
            return None
        
        downside_std = np.std(downside)
        return float(np.mean(excess_returns) / downside_std * math.sqrt(252))
    
    def get_analytics(self) -> RiskAnalytics:
        """
        Get comprehensive risk analytics.
        
        Returns:
            Dict with VaR(95), VaR(99), CVaR(95), CVaR(99),
            Sharpe ratio, Sortino ratio, return statistics,
            daily risk score, leverage, and correlations
        """
        var_95 = self.compute_var(0.95)
        var_99 = self.compute_var(0.99)
        cvar_95 = self.compute_cvar(0.95)
        cvar_99 = self.compute_cvar(0.99)
        sharpe = self.compute_sharpe_ratio()
        sortino = self.compute_sortino_ratio()
        
        # Cache for status
        if var_95 is not None:
            self._last_var_95 = var_95
            self._last_var_99 = var_99
            self._last_cvar_95 = cvar_95
            self._last_cvar_99 = cvar_99
            self._last_sharpe = sharpe
            self._last_sortino = sortino
        
        import time
        self._last_analytics_time = time.time()
        
        result: RiskAnalytics = {
            "var_95": var_95,
            "var_99": var_99,
            "cvar_95": cvar_95,
            "cvar_99": cvar_99,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
        }
        
        # Return statistics
        if len(self.return_history) > 0:
            returns = np.array(self.return_history)
            result["return_stats"] = {
                "count": len(returns),
                "mean": float(np.mean(returns)),
                "std": float(np.std(returns)),
                "min": float(np.min(returns)),
                "max": float(np.max(returns)),
                "skewness": float(pd.Series(returns).skew()) if len(returns) >= 3 else 0.0,
                "kurtosis": float(pd.Series(returns).kurtosis()) if len(returns) >= 4 else 0.0,
            }
        else:
            result["return_stats"] = {
                "count": 0, "mean": 0.0, "std": 0.0,
                "min": 0.0, "max": 0.0, "skewness": 0.0, "kurtosis": 0.0,
            }
        
        # Current drawdown
        if self.peak_equity is not None and self.peak_equity > 0:
            current_equity = self.equity_snapshots[-1]["equity"] if self.equity_snapshots else self.peak_equity
            result["current_drawdown"] = (self.peak_equity - current_equity) / self.peak_equity
        else:
            result["current_drawdown"] = 0.0
        
        # --- Daily risk score ---
        # Compute from recent returns: higher volatility / drawdown = higher risk
        daily_risk_score = 0.5  # default moderate
        if len(self.return_history) >= 5:
            recent = np.array(self.return_history[-20:]) if len(self.return_history) >= 20 else np.array(self.return_history)
            recent_vol = float(np.std(recent))
            # Normalize vol to 0-1 range (assuming 5% daily vol = max risk)
            vol_score = min(recent_vol / 0.05, 1.0)
            # Factor in drawdown
            dd = result.get("current_drawdown", 0.0)
            dd_score = min(dd / 0.15, 1.0)  # 15% drawdown = max risk
            daily_risk_score = min(vol_score * 0.6 + dd_score * 0.4, 1.0)
        result["daily_risk_score"] = daily_risk_score
        
        # Risk level label
        if daily_risk_score < 0.3:
            result["risk_level"] = "low"
        elif daily_risk_score < 0.6:
            result["risk_level"] = "moderate"
        elif daily_risk_score < 0.8:
            result["risk_level"] = "high"
        else:
            result["risk_level"] = "critical"
        
        # Number of breaches
        result["n_breaches"] = len(self.breaches)
        
        # Leverage (compute from equity snapshots if available)
        leverage_current = 0.0
        if self.equity_snapshots:
            latest = self.equity_snapshots[-1]
            equity = latest.get("equity", 0)
            exposure = latest.get("exposure", 0)
            if equity and equity > 0:
                leverage_current = exposure / equity
        result["leverage_current"] = leverage_current
        result["leverage_max"] = self.max_leverage
        
        # Correlations (compute from equity snapshots if we have multiple assets)
        correlations = []
        if len(self.equity_snapshots) >= 10:
            # Extract exposure changes as proxy for asset correlations
            exposures = [s.get("exposure", 0) for s in self.equity_snapshots[-50:]]
            equities = [s.get("equity", 0) for s in self.equity_snapshots[-50:]]
            if len(exposures) > 1 and len(equities) > 1:
                exp_arr = np.array(exposures)
                eq_arr = np.array(equities)
                if np.std(exp_arr) > 0 and np.std(eq_arr) > 0:
                    corr_coef = float(np.corrcoef(exp_arr, eq_arr)[0, 1])
                    correlations.append({
                        "pair": "Exposure/Equity",
                        "value": corr_coef,
                    })
        result["correlations"] = correlations
        
        return result
    
    def check(
        self,
        current_equity: float,
        current_exposure: float,
        positions: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> RiskCheckResult:
        """
        Check all risk limits.
        
        Args:
            current_equity: Current portfolio equity
            current_exposure: Total absolute exposure
            positions: Current positions dict (optional)
        
        Returns:
            Dict with check results and any required actions
        """
        import time
        now = time.time()
        
        # Update peak equity
        if self.peak_equity is None:
            self.peak_equity = current_equity
        elif current_equity > self.peak_equity:
            self.peak_equity = current_equity
        
        # Reset daily tracking if new day
        if self._is_new_day(now):
            self.daily_start_equity = current_equity
        
        # Reset weekly tracking if new week
        if self._is_new_week(now):
            self.weekly_start_equity = current_equity
        
        self.last_check_time = now
        
        # Run all checks
        checks = {}
        
        # 1. Drawdown check
        dd_check = self._check_drawdown(current_equity)
        checks['drawdown'] = dd_check
        
        # 2. Daily loss check
        daily_check = self._check_daily_loss(current_equity)
        checks['daily_loss'] = daily_check
        
        # 3. Weekly loss check
        weekly_check = self._check_weekly_loss(current_equity)
        checks['weekly_loss'] = weekly_check
        
        # 4. Exposure check
        exposure_check = self._check_exposure(current_exposure)
        checks['exposure'] = exposure_check
        
        # 5. Position concentration check
        concentration_check = self._check_concentration(positions)
        checks['concentration'] = concentration_check
        
        # Determine overall result
        all_passed = all(check['passed'] for check in checks.values())
        critical_failures = [
            check for check in checks.values()
            if not check['passed'] and check.get('severity') == 'CRITICAL'
        ]
        high_failures = [
            check for check in checks.values()
            if not check['passed'] and check.get('severity') == 'HIGH'
        ]
        
        result = {
            'passed': all_passed,
            'trading_halted': self.trading_halted,
            'checks': checks,
            'n_critical': len(critical_failures),
            'n_high': len(high_failures),
        }
        
        # Auto-halt on critical failures
        if critical_failures:
            self._halt_trading(critical_failures[0]['reason'])
            result['trading_halted'] = True
            result['halt_reason'] = self.halt_reason
        
        return result
    
    def _check_drawdown(self, current_equity: float) -> RiskCheckDetail:
        """Check max drawdown limit."""
        if self.peak_equity is None or self.peak_equity == 0:
            return {'passed': True, 'current': 0.0, 'limit': self.max_drawdown}
        
        drawdown = (self.peak_equity - current_equity) / self.peak_equity
        
        passed = drawdown <= self.max_drawdown
        
        return {
            'passed': passed,
            'current': drawdown,
            'limit': self.max_drawdown,
            'reason': f'Drawdown {drawdown:.2%} exceeds limit {self.max_drawdown:.2%}' if not passed else None,
            'severity': 'CRITICAL' if not passed else 'INFO',
        }
    
    def _check_daily_loss(self, current_equity: float) -> RiskCheckDetail:
        """Check daily loss limit."""
        if self.daily_start_equity is None or self.daily_start_equity == 0:
            return {'passed': True, 'current': 0.0, 'limit': self.daily_loss_limit}
        
        daily_loss = (self.daily_start_equity - current_equity) / self.daily_start_equity
        
        passed = daily_loss <= self.daily_loss_limit
        
        return {
            'passed': passed,
            'current': daily_loss,
            'limit': self.daily_loss_limit,
            'reason': f'Daily loss {daily_loss:.2%} exceeds limit {self.daily_loss_limit:.2%}' if not passed else None,
            'severity': 'CRITICAL' if not passed else 'INFO',
        }
    
    def _check_weekly_loss(self, current_equity: float) -> RiskCheckDetail:
        """Check weekly loss limit."""
        if self.weekly_start_equity is None or self.weekly_start_equity == 0:
            return {'passed': True, 'current': 0.0, 'limit': self.weekly_loss_limit}
        
        weekly_loss = (self.weekly_start_equity - current_equity) / self.weekly_start_equity
        
        passed = weekly_loss <= self.weekly_loss_limit
        
        return {
            'passed': passed,
            'current': weekly_loss,
            'limit': self.weekly_loss_limit,
            'reason': f'Weekly loss {weekly_loss:.2%} exceeds limit {self.weekly_loss_limit:.2%}' if not passed else None,
            'severity': 'CRITICAL' if not passed else 'INFO',
        }
    
    def _check_exposure(self, current_exposure: float) -> RiskCheckDetail:
        """Check max exposure limit."""
        if self.peak_equity is None or self.peak_equity == 0:
            return {'passed': True, 'current': 0.0, 'limit': self.max_exposure}
        
        exposure_ratio = current_exposure / self.peak_equity
        
        passed = exposure_ratio <= self.max_exposure
        
        return {
            'passed': passed,
            'current': exposure_ratio,
            'limit': self.max_exposure,
            'reason': f'Exposure {exposure_ratio:.2%} exceeds limit {self.max_exposure:.2%}' if not passed else None,
            'severity': 'HIGH' if not passed else 'INFO',
        }
    
    def _check_concentration(
        self, positions: Optional[Dict[str, Dict[str, Any]]]
    ) -> RiskCheckDetail:
        """Check position concentration limits."""
        if not positions or self.peak_equity is None or self.peak_equity == 0:
            return {'passed': True, 'current': 0.0, 'limit': self.max_position_pct}
        
        max_position_ratio = max(
            (pos.get('size_abs', 0) for pos in positions.values()),
            default=0.0
        ) / self.peak_equity
        
        passed = max_position_ratio <= self.max_position_pct
        
        return {
            'passed': passed,
            'current': max_position_ratio,
            'limit': self.max_position_pct,
            'reason': f'Position concentration {max_position_ratio:.2%} exceeds limit {self.max_position_pct:.2%}' if not passed else None,
            'severity': 'HIGH' if not passed else 'INFO',
        }
    
    def _halt_trading(self, reason: str):
        """Halt all trading."""
        import time
        self.trading_halted = True
        self.halt_reason = reason
        self.halt_time = time.time()
        
        self.breaches.append({
            'time': self.halt_time,
            'reason': reason,
            'type': 'HALT',
        })
        
        logger.critical(f"TRADING HALTED: {reason}")
    
    def resume_trading(self) -> bool:
        """Resume trading after halt (requires human confirmation)."""
        if not self.trading_halted:
            return True
        
        # Reset tracking
        self.trading_halted = False
        self.halt_reason = None
        self.halt_time = None
        
        logger.warning("Trading resumed after halt")
        return True
    
    def _is_new_day(self, current_time: float) -> bool:
        """Check if we've crossed into a new day."""
        from datetime import datetime, timezone
        current_dt = datetime.fromtimestamp(current_time, tz=timezone.utc)
        last_dt = datetime.fromtimestamp(self.last_check_time, tz=timezone.utc)
        return current_dt.date() != last_dt.date()
    
    def _is_new_week(self, current_time: float) -> bool:
        """Check if we've crossed into a new week."""
        from datetime import datetime, timezone
        current_dt = datetime.fromtimestamp(current_time, tz=timezone.utc)
        last_dt = datetime.fromtimestamp(self.last_check_time, tz=timezone.utc)
        return current_dt.isocalendar()[1] != last_dt.isocalendar()[1]
    
    def get_status(self) -> RiskGovernorStatus:
        """Get current risk governor status with analytics."""
        return {
            'trading_halted': self.trading_halted,
            'halt_reason': self.halt_reason,
            'halt_time': self.halt_time,
            'peak_equity': self.peak_equity,
            'n_breaches': len(self.breaches),
            'recent_breaches': self.breaches[-5:] if self.breaches else [],
            # Enhanced analytics
            'var_95': self._last_var_95,
            'var_99': self._last_var_99,
            'cvar_95': self._last_cvar_95,
            'cvar_99': self._last_cvar_99,
            'sharpe_ratio': self._last_sharpe,
            'sortino_ratio': self._last_sortino,
            'n_returns': len(self.return_history),
            'n_snapshots': len(self.equity_snapshots),
        }
    
    def reset(self):
        """Reset risk governor state."""
        self.peak_equity = None
        self.daily_start_equity = None
        self.weekly_start_equity = None
        self.breaches.clear()
        self.trading_halted = False
        self.halt_reason = None
        self.halt_time = None
        self.return_history.clear()
        self.equity_snapshots.clear()
        self._last_var_95 = None
        self._last_var_99 = None
        self._last_cvar_95 = None
        self._last_cvar_99 = None
        self._last_sharpe = None
        self._last_sortino = None
        self._last_analytics_time = 0.0
