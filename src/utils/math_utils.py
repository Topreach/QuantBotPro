"""
Mathematical Utilities
======================
Statistical and mathematical helpers for the trading system.
"""

import numpy as np
from typing import List, Optional, Tuple, Union
from scipy import stats


def sharpe_ratio(returns: np.ndarray, risk_free_rate: float = 0.0, periods_per_year: int = 252) -> float:
    """Calculate annualized Sharpe ratio."""
    if len(returns) == 0:
        return 0.0
    excess_returns = returns - risk_free_rate / periods_per_year
    if np.std(excess_returns) == 0:
        return 0.0
    return np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(periods_per_year)


def sortino_ratio(returns: np.ndarray, risk_free_rate: float = 0.0, periods_per_year: int = 252) -> float:
    """Calculate annualized Sortino ratio (downside deviation only)."""
    if len(returns) == 0:
        return 0.0
    excess_returns = returns - risk_free_rate / periods_per_year
    downside = excess_returns[excess_returns < 0]
    if len(downside) == 0 or np.std(downside) == 0:
        return 0.0
    return np.mean(excess_returns) / np.std(downside) * np.sqrt(periods_per_year)


def max_drawdown(equity_curve: np.ndarray) -> Tuple[float, int, int]:
    """
    Calculate maximum drawdown.
    
    Returns:
        Tuple of (max_drawdown_pct, peak_index, trough_index)
    """
    if len(equity_curve) == 0:
        return 0.0, 0, 0
    
    peak = np.maximum.accumulate(equity_curve)
    drawdown = (equity_curve - peak) / peak
    trough_idx = np.argmin(drawdown)
    peak_idx = np.argmax(equity_curve[:trough_idx + 1])
    
    return abs(drawdown[trough_idx]), peak_idx, trough_idx


def calmar_ratio(returns: np.ndarray, periods_per_year: int = 252) -> float:
    """Calculate Calmar ratio (annualized return / max drawdown)."""
    if len(returns) == 0:
        return 0.0
    annual_return = np.mean(returns) * periods_per_year
    equity = np.cumprod(1 + returns)
    mdd, _, _ = max_drawdown(equity)
    if mdd == 0:
        return 0.0
    return annual_return / mdd


def win_rate(returns: np.ndarray) -> float:
    """Calculate win rate (fraction of positive returns)."""
    if len(returns) == 0:
        return 0.0
    return np.mean(returns > 0)


def profit_factor(returns: np.ndarray) -> float:
    """Calculate profit factor (gross profit / gross loss)."""
    if len(returns) == 0:
        return 0.0
    gross_profit = np.sum(returns[returns > 0])
    gross_loss = abs(np.sum(returns[returns < 0]))
    if gross_loss == 0:
        return float('inf') if gross_profit > 0 else 0.0
    return gross_profit / gross_loss


def z_score(values: np.ndarray) -> float:
    """Calculate Z-score of the last value relative to the distribution."""
    if len(values) < 2:
        return 0.0
    mean = np.mean(values)
    std = np.std(values)
    if std == 0:
        return 0.0
    return (values[-1] - mean) / std


def rolling_z_score(values: np.ndarray, window: int) -> np.ndarray:
    """Calculate rolling Z-score."""
    if len(values) < window:
        return np.zeros_like(values)
    
    result = np.zeros_like(values)
    for i in range(window - 1, len(values)):
        window_data = values[i - window + 1:i + 1]
        mean = np.mean(window_data)
        std = np.std(window_data)
        if std > 0:
            result[i] = (values[i] - mean) / std
    return result


def correlation_matrix(returns_matrix: np.ndarray) -> np.ndarray:
    """Calculate correlation matrix from returns matrix (assets x time)."""
    return np.corrcoef(returns_matrix)


def covariance_matrix(returns_matrix: np.ndarray) -> np.ndarray:
    """Calculate covariance matrix from returns matrix (assets x time)."""
    return np.cov(returns_matrix)


def risk_parity_weights(cov_matrix: np.ndarray) -> np.ndarray:
    """
    Calculate risk parity weights (equal risk contribution).
    Uses iterative approach.
    """
    n = cov_matrix.shape[0]
    weights = np.ones(n) / n
    
    for _ in range(100):
        portfolio_var = weights @ cov_matrix @ weights
        marginal_risk = cov_matrix @ weights
        risk_contrib = weights * marginal_risk / portfolio_var
        
        # Adjust weights to equalize risk contribution
        target_risk = 1.0 / n
        weights = weights * (target_risk / risk_contrib)
        weights = weights / np.sum(weights)
    
    return weights


def entropy(probabilities: np.ndarray) -> float:
    """Calculate Shannon entropy of a probability distribution."""
    probabilities = np.array(probabilities)
    probabilities = probabilities[probabilities > 0]
    return -np.sum(probabilities * np.log2(probabilities))


def kullback_leibler_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Calculate KL divergence between two probability distributions."""
    p = np.array(p)
    q = np.array(q)
    p = p[p > 0]
    q = q[q > 0]
    return np.sum(p * np.log(p / q))


def wasserstein_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Calculate Wasserstein (Earth Mover's) distance between two distributions."""
    return stats.wasserstein_distance(p, q)


def exponential_decay_weights(n: int, decay_factor: float = 0.95) -> np.ndarray:
    """Generate exponentially decaying weights for n observations."""
    weights = np.array([decay_factor ** i for i in range(n)])
    return weights / np.sum(weights)


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    """Calculate weighted mean."""
    return np.average(values, weights=weights)


def weighted_std(values: np.ndarray, weights: np.ndarray) -> float:
    """Calculate weighted standard deviation."""
    average = weighted_mean(values, weights)
    variance = np.average((values - average) ** 2, weights=weights)
    return np.sqrt(variance)


def robust_scale(values: np.ndarray) -> np.ndarray:
    """Scale values using median and IQR (robust to outliers)."""
    median = np.median(values)
    q75, q25 = np.percentile(values, [75, 25])
    iqr = q75 - q25
    if iqr == 0:
        return values - median
    return (values - median) / iqr


def min_max_scale(values: np.ndarray, min_val: float = 0.0, max_val: float = 1.0) -> np.ndarray:
    """Min-max scale values to [min_val, max_val]."""
    v_min = np.min(values)
    v_max = np.max(values)
    if v_max == v_min:
        return np.full_like(values, (min_val + max_val) / 2)
    return min_val + (values - v_min) / (v_max - v_min) * (max_val - min_val)
