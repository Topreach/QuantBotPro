"""
Portfolio Health Score
======================
Composite portfolio health scoring system that evaluates portfolio
performance across multiple dimensions: profitability, risk control,
diversification, drawdown control, and consistency.

Produces a single health score (0-100) with detailed breakdowns.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class HealthDimension:
    """A single dimension of portfolio health."""

    name: str
    score: float  # 0-100
    weight: float  # Contribution weight to composite score
    details: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "score": self.score,
            "weight": self.weight,
            "details": self.details,
            "warnings": self.warnings,
        }


@dataclass
class PortfolioHealthResult:
    """Complete portfolio health assessment."""

    composite_score: float  # 0-100
    dimensions: List[HealthDimension]
    rating: str  # Excellent, Good, Fair, Poor, Critical
    top_concerns: List[str]
    recommendations: List[str]
    timestamp: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "composite_score": self.composite_score,
            "dimensions": [d.to_dict() for d in self.dimensions],
            "rating": self.rating,
            "top_concerns": self.top_concerns,
            "recommendations": self.recommendations,
            "timestamp": self.timestamp.isoformat(),
        }


class PortfolioHealthScore:
    """
    Composite portfolio health scoring engine.

    Evaluates portfolio health across:
    - Profitability (returns, Sharpe, win rate)
    - Risk Control (VaR, volatility, position sizing)
    - Diversification (concentration, correlation, sector spread)
    - Drawdown Control (max drawdown, recovery, underwater time)
    - Consistency (monthly returns stability, strategy adherence)
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._config = config or {}

        # Default dimension weights (must sum to 1.0)
        self._weights: Dict[str, float] = {
            "profitability": 0.30,
            "risk_control": 0.25,
            "diversification": 0.20,
            "drawdown_control": 0.15,
            "consistency": 0.10,
        }

        # Override weights from config
        if "weights" in self._config:
            self._weights.update(self._config["weights"])

        logger.info("PortfolioHealthScore initialized")

    def compute(
        self,
        portfolio_value: float,
        returns: Optional[List[float]] = None,
        positions: Optional[List[Dict[str, Any]]] = None,
        risk_metrics: Optional[Dict[str, Any]] = None,
        trade_history: Optional[List[Dict[str, Any]]] = None,
        monthly_returns: Optional[List[float]] = None,
    ) -> PortfolioHealthResult:
        """
        Compute comprehensive portfolio health score.

        Args:
            portfolio_value: Current portfolio value in USD
            returns: Historical daily returns
            positions: Current positions list
            risk_metrics: Current risk metrics dict
            trade_history: Historical trade records
            monthly_returns: Monthly return series

        Returns:
            PortfolioHealthResult with composite score and breakdown
        """
        returns = returns or []
        positions = positions or []
        risk_metrics = risk_metrics or {}
        trade_history = trade_history or []
        monthly_returns = monthly_returns or []

        dimensions: List[HealthDimension] = []

        # 1. Profitability Score
        profit_dim = self._score_profitability(
            returns=returns,
            trade_history=trade_history,
            portfolio_value=portfolio_value,
        )
        dimensions.append(profit_dim)

        # 2. Risk Control Score
        risk_dim = self._score_risk_control(
            risk_metrics=risk_metrics,
            positions=positions,
        )
        dimensions.append(risk_dim)

        # 3. Diversification Score
        div_dim = self._score_diversification(
            positions=positions,
        )
        dimensions.append(div_dim)

        # 4. Drawdown Control Score
        drawdown_dim = self._score_drawdown_control(
            returns=returns,
            risk_metrics=risk_metrics,
        )
        dimensions.append(drawdown_dim)

        # 5. Consistency Score
        consist_dim = self._score_consistency(
            monthly_returns=monthly_returns,
            trade_history=trade_history,
        )
        dimensions.append(consist_dim)

        # Compute composite score
        composite_score = self._compute_composite(dimensions)

        # Determine rating
        rating = self._get_rating(composite_score)

        # Generate concerns and recommendations
        top_concerns = self._identify_concerns(dimensions)
        recommendations = self._generate_recommendations(
            dimensions, top_concerns
        )

        return PortfolioHealthResult(
            composite_score=composite_score,
            dimensions=dimensions,
            rating=rating,
            top_concerns=top_concerns,
            recommendations=recommendations,
        )

    def _score_profitability(
        self,
        returns: List[float],
        trade_history: List[Dict[str, Any]],
        portfolio_value: float,
    ) -> HealthDimension:
        """Score the profitability dimension (0-100)."""
        details: Dict[str, Any] = {}
        warnings: List[str] = []
        score = 50.0  # Start at neutral

        # Sharpe ratio assessment
        if len(returns) > 20:
            returns_arr = np.array(returns)
            sharpe = float(
                np.mean(returns_arr) / (np.std(returns_arr) + 1e-10)
                * np.sqrt(252)
            )
            details["sharpe_ratio"] = round(sharpe, 3)

            if sharpe > 2.0:
                score += 25
            elif sharpe > 1.0:
                score += 15
            elif sharpe > 0.5:
                score += 5
            elif sharpe < -0.5:
                score -= 20
                warnings.append(
                    f"Negative Sharpe ratio ({sharpe:.2f}) indicates poor risk-adjusted returns"
                )
        else:
            details["sharpe_ratio"] = None
            score -= 10
            warnings.append("Insufficient return data for Sharpe calculation")

        # Win rate assessment
        if trade_history:
            wins = sum(
                1
                for t in trade_history
                if t.get("pnl", 0) > 0
            )
            total = len(trade_history)
            win_rate = wins / total if total > 0 else 0
            details["win_rate"] = round(win_rate, 3)
            details["total_trades"] = total

            if win_rate > 0.6:
                score += 15
            elif win_rate > 0.5:
                score += 5
            elif win_rate < 0.4:
                score -= 10
                warnings.append(
                    f"Low win rate ({win_rate:.1%}) suggests strategy issues"
                )
        else:
            details["win_rate"] = None
            details["total_trades"] = 0

        # Total return assessment
        if trade_history:
            total_pnl = sum(t.get("pnl", 0) for t in trade_history)
            total_return_pct = (
                (total_pnl / max(portfolio_value, 1)) * 100
                if portfolio_value > 0
                else 0
            )
            details["total_return_pct"] = round(total_return_pct, 2)

            if total_return_pct > 20:
                score += 10
            elif total_return_pct > 10:
                score += 5
            elif total_return_pct < -10:
                score -= 15
                warnings.append(
                    f"Negative total return ({total_return_pct:.1f}%)"
                )

        # Clamp score
        score = float(np.clip(score, 0, 100))

        return HealthDimension(
            name="profitability",
            score=score,
            weight=self._weights.get("profitability", 0.30),
            details=details,
            warnings=warnings,
        )

    def _score_risk_control(
        self,
        risk_metrics: Dict[str, Any],
        positions: List[Dict[str, Any]],
    ) -> HealthDimension:
        """Score the risk control dimension (0-100)."""
        details: Dict[str, Any] = {}
        warnings: List[str] = []
        score = 50.0

        # VaR assessment
        var_95 = risk_metrics.get("var_95")
        if var_95 is not None:
            details["var_95"] = var_95
            if var_95 < 0.01:  # Less than 1% daily VaR
                score += 20
            elif var_95 < 0.02:
                score += 10
            elif var_95 > 0.05:  # More than 5% daily VaR
                score -= 20
                warnings.append(
                    f"High VaR ({var_95:.1%}) indicates excessive risk"
                )
        else:
            details["var_95"] = None
            score -= 5

        # Volatility assessment
        volatility = risk_metrics.get("volatility")
        if volatility is not None:
            details["volatility"] = volatility
            if volatility < 0.15:  # Low annualized vol
                score += 15
            elif volatility < 0.30:
                score += 5
            elif volatility > 0.50:
                score -= 15
                warnings.append(
                    f"High volatility ({volatility:.1%}) suggests unstable portfolio"
                )
        else:
            details["volatility"] = None

        # Position concentration risk
        if positions:
            total_exposure = sum(
                abs(p.get("market_value", 0)) for p in positions
            )
            if total_exposure > 0:
                max_concentration = max(
                    abs(p.get("market_value", 0)) / total_exposure
                    for p in positions
                )
                details["max_concentration"] = round(max_concentration, 3)

                if max_concentration > 0.5:
                    score -= 20
                    warnings.append(
                        f"High concentration ({max_concentration:.1%}) in single position"
                    )
                elif max_concentration > 0.3:
                    score -= 10
                else:
                    score += 10

            # Leverage check
            total_leverage = risk_metrics.get("leverage", 0)
            details["leverage"] = total_leverage
            if total_leverage > 3:
                score -= 15
                warnings.append(
                    f"High leverage ({total_leverage:.1f}x) increases liquidation risk"
                )
            elif total_leverage > 2:
                score -= 5
        else:
            details["max_concentration"] = None

        # Clamp score
        score = float(np.clip(score, 0, 100))

        return HealthDimension(
            name="risk_control",
            score=score,
            weight=self._weights.get("risk_control", 0.25),
            details=details,
            warnings=warnings,
        )

    def _score_diversification(
        self,
        positions: List[Dict[str, Any]],
    ) -> HealthDimension:
        """Score the diversification dimension (0-100)."""
        details: Dict[str, Any] = {}
        warnings: List[str] = []
        score = 50.0

        if not positions:
            details["num_positions"] = 0
            score -= 20
            warnings.append("No open positions - portfolio is not deployed")
            return HealthDimension(
                name="diversification",
                score=float(np.clip(score, 0, 100)),
                weight=self._weights.get("diversification", 0.20),
                details=details,
                warnings=warnings,
            )

        num_positions = len(positions)
        details["num_positions"] = num_positions

        # Number of positions assessment
        if num_positions >= 10:
            score += 20
        elif num_positions >= 5:
            score += 10
        elif num_positions >= 3:
            score += 5
        elif num_positions == 1:
            score -= 15
            warnings.append(
                "Single position portfolio has no diversification"
            )

        # Sector/strategy diversity
        strategies = set()
        for p in positions:
            strat = p.get("strategy", p.get("type", "unknown"))
            strategies.add(strat)
        details["unique_strategies"] = len(strategies)
        details["strategies"] = list(strategies)

        if len(strategies) >= 3:
            score += 15
        elif len(strategies) >= 2:
            score += 5
        else:
            score -= 10
            warnings.append(
                "All positions use the same strategy - no strategy diversification"
            )

        # Asset correlation risk (if we have position returns)
        # This is a simplified check based on position types
        asset_types = set()
        for p in positions:
            at = p.get("asset_type", p.get("symbol", "unknown"))
            asset_types.add(at)
        details["unique_assets"] = len(asset_types)

        # Clamp score
        score = float(np.clip(score, 0, 100))

        return HealthDimension(
            name="diversification",
            score=score,
            weight=self._weights.get("diversification", 0.20),
            details=details,
            warnings=warnings,
        )

    def _score_drawdown_control(
        self,
        returns: List[float],
        risk_metrics: Dict[str, Any],
    ) -> HealthDimension:
        """Score the drawdown control dimension (0-100)."""
        details: Dict[str, Any] = {}
        warnings: List[str] = []
        score = 50.0

        # Max drawdown assessment
        max_dd = risk_metrics.get("max_drawdown")
        if max_dd is not None:
            details["max_drawdown"] = max_dd
            if max_dd < 0.05:  # Less than 5% drawdown
                score += 25
            elif max_dd < 0.10:
                score += 15
            elif max_dd < 0.20:
                score += 5
            elif max_dd > 0.35:
                score -= 25
                warnings.append(
                    f"Severe max drawdown ({max_dd:.1%}) indicates poor risk management"
                )
            elif max_dd > 0.25:
                score -= 15
                warnings.append(
                    f"Large max drawdown ({max_dd:.1%}) needs attention"
                )
        else:
            details["max_drawdown"] = None

        # Current drawdown from peak
        if len(returns) > 0:
            returns_arr = np.array(returns)
            cumulative = np.cumprod(1 + returns_arr)
            running_max = np.maximum.accumulate(cumulative)
            drawdowns = (cumulative - running_max) / running_max
            current_dd = float(drawdowns[-1]) if len(drawdowns) > 0 else 0
            details["current_drawdown"] = round(current_dd, 4)

            if current_dd < -0.15:
                warnings.append(
                    f"Currently in {abs(current_dd):.1%} drawdown"
                )
                score -= 15
            elif current_dd < -0.05:
                score -= 5

            # Time underwater
            underwater_days = int(np.sum(drawdowns < 0))
            details["underwater_days"] = underwater_days
            total_days = len(drawdowns)
            underwater_pct = underwater_days / total_days if total_days > 0 else 0
            details["underwater_pct"] = round(underwater_pct, 3)

            if underwater_pct > 0.5:
                score -= 10
                warnings.append(
                    f"Portfolio underwater {underwater_pct:.0%} of the time"
                )
        else:
            details["current_drawdown"] = None
            details["underwater_days"] = 0

        # Clamp score
        score = float(np.clip(score, 0, 100))

        return HealthDimension(
            name="drawdown_control",
            score=score,
            weight=self._weights.get("drawdown_control", 0.15),
            details=details,
            warnings=warnings,
        )

    def _score_consistency(
        self,
        monthly_returns: List[float],
        trade_history: List[Dict[str, Any]],
    ) -> HealthDimension:
        """Score the consistency dimension (0-100)."""
        details: Dict[str, Any] = {}
        warnings: List[str] = []
        score = 50.0

        # Monthly return consistency
        if len(monthly_returns) >= 3:
            monthly_arr = np.array(monthly_returns)
            positive_months = int(np.sum(monthly_arr > 0))
            total_months = len(monthly_arr)
            consistency_ratio = positive_months / total_months
            details["positive_month_ratio"] = round(consistency_ratio, 3)
            details["total_months"] = total_months

            if consistency_ratio > 0.75:
                score += 25
            elif consistency_ratio > 0.6:
                score += 15
            elif consistency_ratio > 0.5:
                score += 5
            elif consistency_ratio < 0.3:
                score -= 20
                warnings.append(
                    f"Low monthly consistency ({consistency_ratio:.0%} positive months)"
                )

            # Monthly return volatility
            monthly_std = float(np.std(monthly_arr))
            details["monthly_std"] = round(monthly_std, 4)
            if monthly_std > 0.15:
                score -= 10
                warnings.append(
                    "High monthly return volatility indicates inconsistency"
                )
        else:
            details["positive_month_ratio"] = None
            details["total_months"] = len(monthly_returns)
            score -= 10

        # Trade consistency
        if len(trade_history) >= 10:
            pnls = [t.get("pnl", 0) for t in trade_history]
            pnl_arr = np.array(pnls)
            positive_trades = int(np.sum(pnl_arr > 0))
            total_trades = len(pnl_arr)
            trade_consistency = positive_trades / total_trades
            details["positive_trade_ratio"] = round(trade_consistency, 3)

            if trade_consistency > 0.6:
                score += 15
            elif trade_consistency < 0.35:
                score -= 10
                warnings.append(
                    "Low trade win rate indicates inconsistent strategy execution"
                )

            # Profit factor
            gross_profit = float(np.sum(pnl_arr[pnl_arr > 0]))
            gross_loss = abs(float(np.sum(pnl_arr[pnl_arr < 0])))
            profit_factor = (
                gross_profit / gross_loss if gross_loss > 0 else float("inf")
            )
            details["profit_factor"] = (
                round(profit_factor, 2) if profit_factor != float("inf") else None
            )

            if 0 < profit_factor < 1.0:
                score -= 15
                warnings.append(
                    f"Profit factor below 1.0 ({profit_factor:.2f}) - strategy losing money"
                )
            elif profit_factor > 2.0:
                score += 10
        else:
            details["positive_trade_ratio"] = None
            details["profit_factor"] = None

        # Clamp score
        score = float(np.clip(score, 0, 100))

        return HealthDimension(
            name="consistency",
            score=score,
            weight=self._weights.get("consistency", 0.10),
            details=details,
            warnings=warnings,
        )

    def _compute_composite(
        self, dimensions: List[HealthDimension]
    ) -> float:
        """Compute weighted composite score."""
        total_weight = sum(d.weight for d in dimensions)
        if total_weight == 0:
            return 0.0
        composite = sum(d.score * d.weight for d in dimensions) / total_weight
        return round(float(np.clip(composite, 0, 100)), 1)

    def _get_rating(self, score: float) -> str:
        """Convert numeric score to rating."""
        if score >= 85:
            return "Excellent"
        elif score >= 70:
            return "Good"
        elif score >= 50:
            return "Fair"
        elif score >= 30:
            return "Poor"
        else:
            return "Critical"

    def _identify_concerns(
        self, dimensions: List[HealthDimension]
    ) -> List[str]:
        """Identify top concerns from dimension warnings."""
        all_warnings = []
        for dim in dimensions:
            all_warnings.extend(dim.warnings)
        return all_warnings[:5]  # Top 5 concerns

    def _generate_recommendations(
        self,
        dimensions: List[HealthDimension],
        concerns: List[str],
    ) -> List[str]:
        """Generate actionable recommendations based on scores."""
        recommendations: List[str] = []

        for dim in dimensions:
            if dim.score < 40:
                if dim.name == "profitability":
                    recommendations.append(
                        "Review strategy parameters and consider reducing "
                        "position sizes until profitability improves"
                    )
                elif dim.name == "risk_control":
                    recommendations.append(
                        "Reduce position sizes and tighten stop-losses "
                        "to bring risk metrics within acceptable ranges"
                    )
                elif dim.name == "diversification":
                    recommendations.append(
                        "Add uncorrelated strategies and assets to "
                        "improve portfolio diversification"
                    )
                elif dim.name == "drawdown_control":
                    recommendations.append(
                        "Implement dynamic drawdown limits and consider "
                        "adding tail-hedge strategies"
                    )
                elif dim.name == "consistency":
                    recommendations.append(
                        "Review trade execution quality and consider "
                        "automating strategy entry/exit rules"
                    )

        if not recommendations:
            recommendations.append(
                "Portfolio health is satisfactory. Continue monitoring "
                "and rebalance quarterly."
            )

        return recommendations

    def get_status(self) -> Dict[str, Any]:
        """Get engine status."""
        return {
            "dimension_weights": self._weights,
        }
