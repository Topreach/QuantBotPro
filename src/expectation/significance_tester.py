"""
Statistical significance testing for strategy performance and drift detection.
Provides Z-score, t-test, bootstrap, and Bayesian significance testing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
from scipy import stats as scipy_stats


class SignificanceMethod(Enum):
    """Supported significance testing methods."""
    ZSCORE = "zscore"
    TTEST = "ttest"
    BOOTSTRAP = "bootstrap"
    BAYESIAN = "bayesian"
    MANN_WHITNEY = "mann_whitney"


class TestDirection(Enum):
    """Direction of the significance test."""
    TWO_SIDED = "two_sided"
    GREATER = "greater"
    LESS = "less"


@dataclass
class SignificanceResult:
    """Result of a significance test."""
    statistic: float
    p_value: float
    is_significant: bool
    method: str
    alpha: float
    effect_size: float
    confidence_interval: Tuple[float, float]
    details: Dict[str, Any] = field(default_factory=dict)


class SignificanceTester:
    """
    Statistical significance testing for strategy performance evaluation.
    Supports multiple testing methodologies with multiple comparison correction.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._config = config or {}
        self._default_alpha = self._config.get("alpha", 0.05)
        self._default_method = SignificanceMethod(
            self._config.get("method", "zscore")
        )
        self._bootstrap_iterations = self._config.get("bootstrap_iterations", 10000)
        self._test_history: List[Dict[str, Any]] = []
        self._max_history = self._config.get("max_history", 10000)

    def test_drift(
        self,
        current_mean: float,
        historical_mean: float,
        historical_std: float,
        n_observations: int,
        alpha: Optional[float] = None,
    ) -> SignificanceResult:
        """
        Test if current performance has significantly drifted from historical baseline.
        This is the core test used by DriftEngine.
        """
        alpha = alpha or self._default_alpha

        if historical_std <= 0 or n_observations < 2:
            return SignificanceResult(
                statistic=0.0,
                p_value=1.0,
                is_significant=False,
                method="zscore",
                alpha=alpha,
                effect_size=0.0,
                confidence_interval=(0.0, 0.0),
                details={"error": "insufficient_data"},
            )

        # Z-score test
        se = historical_std / np.sqrt(n_observations)
        z_score = (current_mean - historical_mean) / max(se, 1e-10)
        p_value = 2 * (1 - scipy_stats.norm.cdf(abs(z_score)))

        # Effect size (Cohen's d)
        effect_size = (current_mean - historical_mean) / max(historical_std, 1e-10)

        # Confidence interval
        ci = scipy_stats.norm.interval(
            1 - alpha,
            loc=current_mean,
            scale=se,
        )

        result = SignificanceResult(
            statistic=float(z_score),
            p_value=float(p_value),
            is_significant=bool(p_value < alpha),
            method="zscore",
            alpha=alpha,
            effect_size=float(effect_size),
            confidence_interval=(float(ci[0]), float(ci[1])),
            details={
                "current_mean": float(current_mean),
                "historical_mean": float(historical_mean),
                "historical_std": float(historical_std),
                "n_observations": n_observations,
                "standard_error": float(se),
            },
        )

        self._record_test(result, "drift_test")
        return result

    def test_strategy_performance(
        self,
        strategy_returns: np.ndarray,
        benchmark_returns: Optional[np.ndarray] = None,
        method: Optional[SignificanceMethod] = None,
        alpha: Optional[float] = None,
    ) -> SignificanceResult:
        """
        Test if a strategy's returns are significantly different from zero or a benchmark.
        """
        method = method or self._default_method
        alpha = alpha or self._default_alpha

        if len(strategy_returns) < 5:
            return SignificanceResult(
                statistic=0.0,
                p_value=1.0,
                is_significant=False,
                method=method.value,
                alpha=alpha,
                effect_size=0.0,
                confidence_interval=(0.0, 0.0),
                details={"error": "insufficient_data"},
            )

        if method == SignificanceMethod.ZSCORE:
            return self._zscore_test(strategy_returns, benchmark_returns, alpha)
        elif method == SignificanceMethod.TTEST:
            return self._ttest(strategy_returns, benchmark_returns, alpha)
        elif method == SignificanceMethod.BOOTSTRAP:
            return self._bootstrap_test(strategy_returns, benchmark_returns, alpha)
        elif method == SignificanceMethod.BAYESIAN:
            return self._bayesian_test(strategy_returns, benchmark_returns, alpha)
        elif method == SignificanceMethod.MANN_WHITNEY:
            return self._mann_whitney_test(strategy_returns, benchmark_returns, alpha)
        else:
            return self._zscore_test(strategy_returns, benchmark_returns, alpha)

    def test_correlation(
        self,
        x: np.ndarray,
        y: np.ndarray,
        alpha: Optional[float] = None,
    ) -> SignificanceResult:
        """Test if two series are significantly correlated."""
        alpha = alpha or self._default_alpha

        if len(x) < 5 or len(y) < 5:
            return SignificanceResult(
                statistic=0.0,
                p_value=1.0,
                is_significant=False,
                method="pearson",
                alpha=alpha,
                effect_size=0.0,
                confidence_interval=(0.0, 0.0),
                details={"error": "insufficient_data"},
            )

        corr, p_value = scipy_stats.pearsonr(x, y)
        n = len(x)

        # Fisher z-transformation for CI
        z = np.arctanh(corr)
        se = 1.0 / np.sqrt(n - 3)
        ci_z = scipy_stats.norm.interval(1 - alpha, loc=z, scale=se)
        ci = (float(np.tanh(ci_z[0])), float(np.tanh(ci_z[1])))

        result = SignificanceResult(
            statistic=float(corr),
            p_value=float(p_value),
            is_significant=bool(p_value < alpha),
            method="pearson",
            alpha=alpha,
            effect_size=float(corr ** 2),
            confidence_interval=ci,
            details={"n_observations": n, "fisher_z": float(z)},
        )

        self._record_test(result, "correlation_test")
        return result

    def multiple_testing_correction(
        self,
        p_values: np.ndarray,
        method: str = "bonferroni",
    ) -> np.ndarray:
        """
        Apply multiple testing correction (Bonferroni, Holm, Benjamini-Hochberg).
        """
        n_tests = len(p_values)
        if n_tests == 0:
            return p_values

        if method == "bonferroni":
            return np.minimum(p_values * n_tests, 1.0)
        elif method == "holm":
            sorted_idx = np.argsort(p_values)
            sorted_p = p_values[sorted_idx]
            corrected = np.maximum.accumulate(
                np.minimum(sorted_p * (n_tests - np.arange(n_tests)), 1.0)
            )
            result = np.empty_like(p_values)
            result[sorted_idx] = corrected
            return result
        elif method == "benjamini_hochberg":
            sorted_idx = np.argsort(p_values)
            sorted_p = p_values[sorted_idx]
            corrected = np.minimum.accumulate(
                sorted_p * n_tests / (np.arange(n_tests) + 1)
            )[::-1][::-1]
            corrected = np.minimum(corrected[::-1], 1.0)[::-1]
            result = np.empty_like(p_values)
            result[sorted_idx] = corrected
            return result
        else:
            return p_values

    def _zscore_test(
        self,
        returns: np.ndarray,
        benchmark: Optional[np.ndarray],
        alpha: float,
    ) -> SignificanceResult:
        """Z-score test against zero or benchmark mean."""
        if benchmark is not None:
            diff = returns - benchmark
        else:
            diff = returns

        mean = np.mean(diff)
        std = np.std(diff, ddof=1)
        n = len(diff)

        if std == 0:
            return SignificanceResult(
                statistic=0.0, p_value=1.0, is_significant=False,
                method="zscore", alpha=alpha, effect_size=0.0,
                confidence_interval=(0.0, 0.0),
                details={"error": "zero_variance"},
            )

        se = std / np.sqrt(n)
        z = mean / se
        p_value = 2 * (1 - scipy_stats.norm.cdf(abs(z)))
        effect_size = mean / std
        ci = scipy_stats.norm.interval(1 - alpha, loc=mean, scale=se)

        result = SignificanceResult(
            statistic=float(z), p_value=float(p_value),
            is_significant=bool(p_value < alpha),
            method="zscore", alpha=alpha, effect_size=float(effect_size),
            confidence_interval=(float(ci[0]), float(ci[1])),
            details={"mean": float(mean), "std": float(std), "n": n},
        )
        self._record_test(result, "zscore_test")
        return result

    def _ttest(
        self,
        returns: np.ndarray,
        benchmark: Optional[np.ndarray],
        alpha: float,
    ) -> SignificanceResult:
        """One-sample or two-sample t-test."""
        if benchmark is not None:
            t_stat, p_value = scipy_stats.ttest_ind(returns, benchmark)
            effect_size = (np.mean(returns) - np.mean(benchmark)) / np.sqrt(
                (np.std(returns, ddof=1) ** 2 / len(returns)) +
                (np.std(benchmark, ddof=1) ** 2 / len(benchmark))
            )
        else:
            t_stat, p_value = scipy_stats.ttest_1samp(returns, 0.0)
            effect_size = np.mean(returns) / (np.std(returns, ddof=1) + 1e-10)

        n = len(returns)
        mean = np.mean(returns)
        se = np.std(returns, ddof=1) / np.sqrt(n)
        ci = scipy_stats.t.interval(1 - alpha, df=n - 1, loc=mean, scale=se)

        result = SignificanceResult(
            statistic=float(t_stat), p_value=float(p_value),
            is_significant=bool(p_value < alpha),
            method="ttest", alpha=alpha, effect_size=float(effect_size),
            confidence_interval=(float(ci[0]), float(ci[1])),
            details={"degrees_freedom": n - 1, "n": n},
        )
        self._record_test(result, "ttest")
        return result

    def _bootstrap_test(
        self,
        returns: np.ndarray,
        benchmark: Optional[np.ndarray],
        alpha: float,
    ) -> SignificanceResult:
        """Bootstrap-based significance test (distribution-free)."""
        n = len(returns)
        observed_mean = np.mean(returns)

        if benchmark is not None:
            null_mean = np.mean(benchmark)
            combined = np.concatenate([returns, benchmark])
        else:
            null_mean = 0.0
            combined = returns - np.mean(returns)

        # Bootstrap null distribution
        bootstrap_means = np.zeros(self._bootstrap_iterations)
        for i in range(self._bootstrap_iterations):
            sample = np.random.choice(combined, size=n, replace=True)
            bootstrap_means[i] = np.mean(sample)

        # Calculate p-value
        diff = observed_mean - null_mean
        extreme_count = np.sum(np.abs(bootstrap_means - null_mean) >= abs(diff))
        p_value = extreme_count / self._bootstrap_iterations

        # Percentile CI
        ci_lower = np.percentile(bootstrap_means, 100 * alpha / 2)
        ci_upper = np.percentile(bootstrap_means, 100 * (1 - alpha / 2))

        effect_size = diff / (np.std(returns, ddof=1) + 1e-10)

        result = SignificanceResult(
            statistic=float(observed_mean), p_value=float(p_value),
            is_significant=bool(p_value < alpha),
            method="bootstrap", alpha=alpha, effect_size=float(effect_size),
            confidence_interval=(float(ci_lower), float(ci_upper)),
            details={
                "n_bootstrap": self._bootstrap_iterations,
                "null_mean": float(null_mean),
                "observed_mean": float(observed_mean),
            },
        )
        self._record_test(result, "bootstrap_test")
        return result

    def _bayesian_test(
        self,
        returns: np.ndarray,
        benchmark: Optional[np.ndarray],
        alpha: float,
    ) -> SignificanceResult:
        """Bayesian significance test using conjugate priors."""
        n = len(returns)
        observed_mean = np.mean(returns)
        observed_std = np.std(returns, ddof=1)

        # Conjugate prior: Normal-Inverse-Gamma
        mu_0 = 0.0  # Prior mean
        kappa_0 = 1.0  # Prior sample size
        alpha_0 = 2.0  # Prior shape
        beta_0 = 1.0  # Prior scale

        # Posterior parameters
        kappa_n = kappa_0 + n
        mu_n = (kappa_0 * mu_0 + n * observed_mean) / kappa_n
        alpha_n = alpha_0 + n / 2
        beta_n = beta_0 + 0.5 * np.sum((returns - observed_mean) ** 2) + \
                 (kappa_0 * n * (observed_mean - mu_0) ** 2) / (2 * kappa_n)

        # Posterior variance of the mean
        posterior_var = beta_n / (alpha_n * kappa_n)
        posterior_sd = np.sqrt(posterior_var)

        # Probability that mean > 0
        prob_positive = 1 - scipy_stats.t.cdf(0, df=2 * alpha_n, loc=mu_n, scale=posterior_sd)

        # Bayes factor approximation
        if benchmark is not None:
            bf = np.exp(scipy_stats.t.logpdf(0, df=2 * alpha_n, loc=mu_n, scale=posterior_sd) -
                        scipy_stats.t.logpdf(0, df=2 * alpha_n, loc=np.mean(benchmark),
                                             scale=posterior_sd))
        else:
            bf = prob_positive / (1 - prob_positive + 1e-10)

        # Credible interval
        ci = scipy_stats.t.interval(1 - alpha, df=2 * alpha_n, loc=mu_n, scale=posterior_sd)

        effect_size = mu_n / (np.std(returns, ddof=1) + 1e-10)

        result = SignificanceResult(
            statistic=float(mu_n), p_value=float(1 - prob_positive),
            is_significant=bool(prob_positive > 1 - alpha),
            method="bayesian", alpha=alpha, effect_size=float(effect_size),
            confidence_interval=(float(ci[0]), float(ci[1])),
            details={
                "prob_positive": float(prob_positive),
                "bayes_factor": float(bf),
                "posterior_mean": float(mu_n),
                "posterior_sd": float(posterior_sd),
            },
        )
        self._record_test(result, "bayesian_test")
        return result

    def _mann_whitney_test(
        self,
        returns: np.ndarray,
        benchmark: Optional[np.ndarray],
        alpha: float,
    ) -> SignificanceResult:
        """Mann-Whitney U test (non-parametric)."""
        if benchmark is not None:
            u_stat, p_value = scipy_stats.mannwhitneyu(returns, benchmark, alternative="two-sided")
            effect_size = u_stat / (len(returns) * len(benchmark))
            n = len(returns) + len(benchmark)
        else:
            # Compare against zero-median
            u_stat, p_value = scipy_stats.wilcoxon(returns)
            effect_size = u_stat / (len(returns) * (len(returns) + 1) / 2)
            n = len(returns)

        result = SignificanceResult(
            statistic=float(u_stat), p_value=float(p_value),
            is_significant=bool(p_value < alpha),
            method="mann_whitney", alpha=alpha, effect_size=float(effect_size),
            confidence_interval=(0.0, 0.0),
            details={"n_total": n},
        )
        self._record_test(result, "mann_whitney_test")
        return result

    def _record_test(self, result: SignificanceResult, test_type: str):
        """Record a test in history."""
        record = {
            "test_type": test_type,
            "method": result.method,
            "statistic": result.statistic,
            "p_value": result.p_value,
            "is_significant": result.is_significant,
            "effect_size": result.effect_size,
        }
        self._test_history.append(record)
        if len(self._test_history) > self._max_history:
            self._test_history.pop(0)

    def get_test_history(
        self,
        limit: int = 100,
        significant_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """Get recent test history."""
        history = self._test_history[-limit:]
        if significant_only:
            history = [h for h in history if h["is_significant"]]
        return history

    def get_statistics(self) -> Dict[str, Any]:
        """Get significance tester statistics."""
        if not self._test_history:
            return {"total_tests": 0}

        significant = sum(1 for h in self._test_history if h["is_significant"])
        return {
            "total_tests": len(self._test_history),
            "significant_tests": significant,
            "significance_rate": significant / max(len(self._test_history), 1),
            "methods_used": list(set(h["method"] for h in self._test_history)),
        }

    def reset(self):
        """Reset the tester state."""
        self._test_history.clear()
