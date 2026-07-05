"""
Copilot Engine
==============
Main orchestrator for the AI Trading Copilot. Takes user queries,
routes them through the query analyzer, generates explanations via
the explanation engine, and produces natural-language responses.

Key Concepts:
- CopilotResponse: Complete response to a user query
- CopilotEngine: Orchestrates query analysis, explanation, and response generation
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from alpha_research.alpha_factory import AlphaFactory, AlphaSignal
from copilot.explanation_engine import (
    ExplanationEngine,
    FeatureAttribution,
    PredictionExplanation,
)
from copilot.query_analyzer import (
    AnalyzedQuery,
    QueryAnalyzer,
    QueryType,
)

logger = logging.getLogger(__name__)


@dataclass
class CopilotResponse:
    """Complete response from the AI Trading Copilot."""

    query_type: str  # why_buy, why_sell, market_outlook, etc.
    natural_language: str  # Human-readable explanation
    supporting_data: Dict[str, Any]  # Structured data backing the response
    confidence: float  # Overall confidence in the response
    recommendations: List[str]  # Actionable recommendations
    timestamp: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_type": self.query_type,
            "natural_language": self.natural_language,
            "supporting_data": self.supporting_data,
            "confidence": self.confidence,
            "recommendations": self.recommendations,
            "timestamp": self.timestamp.isoformat(),
        }


# Template fragments for natural language generation
SIGNAL_TEMPLATES: Dict[str, str] = {
    "strong_buy": (
        "Strong buy signal for {symbol}. The system shows high conviction "
        "({confidence:.0%} confidence) driven primarily by {top_factors}. "
        "{regime_context}"
    ),
    "buy": (
        "Buy signal for {symbol} with {confidence:.0%} confidence. "
        "Key drivers include {top_factors}. {regime_context}"
    ),
    "neutral": (
        "Neutral on {symbol} — mixed signals across factors. "
        "{top_factors} are balanced against opposing indicators. "
        "{regime_context}"
    ),
    "sell": (
        "Sell signal for {symbol} with {confidence:.0%} confidence. "
        "Primary concerns: {top_factors}. {regime_context}"
    ),
    "strong_sell": (
        "Strong sell signal for {symbol}! High conviction "
        "({confidence:.0%} confidence) driven by {top_factors}. "
        "{regime_context}"
    ),
}

MARKET_OUTLOOK_TEMPLATE = (
    "Current market regime is {regime} with {stability:.0%} stability. "
    "The system is {positioning} across {n_positions} active positions. "
    "Top performing factors: {top_factors}. "
    "Risk level: {risk_level}."
)

RISK_TEMPLATE = (
    "Portfolio risk assessment: VaR(95%) is {var_95:.2%}, "
    "current drawdown is {drawdown:.2%}, "
    "and portfolio volatility is {volatility:.2%}. "
    "The largest concentration risk is {top_concentration}. "
    "{recommendations}"
)

PORTFOLIO_TEMPLATE = (
    "Portfolio value: ${portfolio_value:,.2f} with "
    "{total_pnl:+,.2f} ({total_pnl_pct:+.2%}) total P&L. "
    "Win rate: {win_rate:.0%} across {total_trades} trades. "
    "Current exposure: {exposure:.0%} of equity."
)


class CopilotEngine:
    """
    Main copilot engine that orchestrates query analysis, explanation
    generation, and natural-language response construction.

    The engine connects the QueryAnalyzer, ExplanationEngine, and
    AlphaFactory to provide comprehensive trading explanations.
    """

    def __init__(
        self,
        alpha_factory: Optional[AlphaFactory] = None,
        explanation_engine: Optional[ExplanationEngine] = None,
        query_analyzer: Optional[QueryAnalyzer] = None,
    ):
        self._alpha_factory = alpha_factory
        self._explanation_engine = explanation_engine or ExplanationEngine(
            alpha_factory
        )
        self._query_analyzer = query_analyzer or QueryAnalyzer()
        self._responses: List[CopilotResponse] = []
        self._max_responses = 10000

        if alpha_factory:
            self._explanation_engine.set_alpha_factory(alpha_factory)

        logger.info("CopilotEngine initialized")

    def set_alpha_factory(self, alpha_factory: AlphaFactory) -> None:
        """Set or update the alpha factory reference."""
        self._alpha_factory = alpha_factory
        self._explanation_engine.set_alpha_factory(alpha_factory)

    def answer_query(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> CopilotResponse:
        """
        Answer a user query with a natural-language response.

        Args:
            query: The user's natural-language query
            context: Optional context including portfolio state, positions, etc.

        Returns:
            A CopilotResponse with natural language explanation and supporting data
        """
        context = context or {}

        # Analyze the query
        analyzed = self._query_analyzer.analyze(query)

        # Route to the appropriate handler based on query type
        response = self._route_query(analyzed, context)

        self._responses.append(response)
        self._trim_responses()

        return response

    def _route_query(
        self,
        analyzed: AnalyzedQuery,
        context: Dict[str, Any],
    ) -> CopilotResponse:
        """Route an analyzed query to the appropriate handler."""
        query_type = analyzed.query_type

        if query_type == QueryType.WHY_BUY:
            return self._handle_why_buy(analyzed, context)
        elif query_type == QueryType.WHY_SELL:
            return self._handle_why_sell(analyzed, context)
        elif query_type == QueryType.SIGNAL_EXPLANATION:
            return self._handle_signal_explanation(analyzed, context)
        elif query_type == QueryType.MARKET_OUTLOOK:
            return self._handle_market_outlook(analyzed, context)
        elif query_type == QueryType.RISK_ASSESSMENT:
            return self._handle_risk_assessment(analyzed, context)
        elif query_type == QueryType.PORTFOLIO_STATUS:
            return self._handle_portfolio_status(analyzed, context)
        elif query_type == QueryType.POSITION_QUERY:
            return self._handle_position_query(analyzed, context)
        else:
            return self._handle_general(analyzed, context)

    def _handle_why_buy(
        self,
        analyzed: AnalyzedQuery,
        context: Dict[str, Any],
    ) -> CopilotResponse:
        """Handle 'Why are we buying X?' queries."""
        symbol = analyzed.symbols[0] if analyzed.symbols else "BTC"

        # Get explanation from the engine
        explanation = self._explanation_engine.explain_from_factory(
            symbol,
            alternative_data=context.get("alternative_data"),
            regime=context.get("regime"),
        )

        if explanation is None:
            return CopilotResponse(
                query_type=QueryType.WHY_BUY.value,
                natural_language=(
                    f"I don't have a current signal for {symbol} to analyze. "
                    "The system may not have generated a signal yet, or "
                    "there may be insufficient data."
                ),
                supporting_data={"symbol": symbol, "signal_available": False},
                confidence=0.5,
                recommendations=["Check data availability for the symbol"],
            )

        # Generate natural language
        nl = self._build_signal_explanation(explanation)

        # Build recommendations
        recommendations = self._build_recommendations(explanation, context)

        return CopilotResponse(
            query_type=QueryType.WHY_BUY.value,
            natural_language=nl,
            supporting_data=explanation.to_dict(),
            confidence=explanation.confidence,
            recommendations=recommendations,
        )

    def _handle_why_sell(
        self,
        analyzed: AnalyzedQuery,
        context: Dict[str, Any],
    ) -> CopilotResponse:
        """Handle 'Why did we sell X?' queries."""
        symbol = analyzed.symbols[0] if analyzed.symbols else "ETH"

        explanation = self._explanation_engine.explain_from_factory(
            symbol,
            alternative_data=context.get("alternative_data"),
            regime=context.get("regime"),
        )

        if explanation is None:
            return CopilotResponse(
                query_type=QueryType.WHY_SELL.value,
                natural_language=(
                    f"I don't have a recent signal for {symbol} to analyze."
                ),
                supporting_data={"symbol": symbol, "signal_available": False},
                confidence=0.5,
                recommendations=[],
            )

        nl = self._build_signal_explanation(explanation)
        recommendations = self._build_recommendations(explanation, context)

        return CopilotResponse(
            query_type=QueryType.WHY_SELL.value,
            natural_language=nl,
            supporting_data=explanation.to_dict(),
            confidence=explanation.confidence,
            recommendations=recommendations,
        )

    def _handle_signal_explanation(
        self,
        analyzed: AnalyzedQuery,
        context: Dict[str, Any],
    ) -> CopilotResponse:
        """Handle 'Explain the signal for X' queries."""
        symbol = analyzed.symbols[0] if analyzed.symbols else "BTC"

        explanation = self._explanation_engine.explain_from_factory(
            symbol,
            alternative_data=context.get("alternative_data"),
            regime=context.get("regime"),
        )

        if explanation is None:
            return CopilotResponse(
                query_type=QueryType.SIGNAL_EXPLANATION.value,
                natural_language=(
                    f"No signal available for {symbol} to explain."
                ),
                supporting_data={"symbol": symbol},
                confidence=0.5,
                recommendations=[],
            )

        # Detailed explanation with feature breakdown
        feature_lines = []
        for i, feat in enumerate(explanation.top_features[:5], 1):
            direction_emoji = "📈" if feat.direction == "bullish" else "📉"
            feature_lines.append(
                f"  {i}. {feat.description}: {feat.importance:+.3f} "
                f"{direction_emoji} ({feat.direction})"
            )

        features_str = "\n".join(feature_lines)

        nl = (
            f"Signal explanation for {symbol}:\n\n"
            f"Signal: {explanation.signal.upper()} "
            f"(value: {explanation.signal_value:+.3f}, "
            f"confidence: {explanation.confidence:.0%})\n\n"
            f"Top contributing factors:\n{features_str}\n\n"
        )

        if explanation.regime_context:
            regime = explanation.regime_context.get("regime", "unknown")
            nl += f"Market regime: {regime}\n"

        if explanation.similar_setups.get("n_similar", 0) > 0:
            win_rate = explanation.similar_setups.get("win_rate")
            n_similar = explanation.similar_setups["n_similar"]
            if win_rate is not None:
                nl += (
                    f"\nHistorical performance: {win_rate:.0%} win rate "
                    f"across {n_similar} similar setups"
                )

        recommendations = self._build_recommendations(explanation, context)

        return CopilotResponse(
            query_type=QueryType.SIGNAL_EXPLANATION.value,
            natural_language=nl,
            supporting_data=explanation.to_dict(),
            confidence=explanation.confidence,
            recommendations=recommendations,
        )

    def _handle_market_outlook(
        self,
        analyzed: AnalyzedQuery,
        context: Dict[str, Any],
    ) -> CopilotResponse:
        """Handle 'What's the market outlook?' queries."""
        regime = context.get("regime", {})
        positions = context.get("positions", [])
        alpha_status = (
            self._alpha_factory.get_status() if self._alpha_factory else {}
        )

        regime_name = regime.get("regime", "unknown")
        stability = regime.get("stability", 0.5)

        # Determine positioning
        n_positions = len(positions)
        if n_positions > 0:
            positioning = "actively trading"
        else:
            positioning = "waiting for opportunities"

        # Get top factors
        top_factors_str = "N/A"
        if self._alpha_factory:
            top = self._alpha_factory.get_top_factors(top_n=3)
            if top:
                top_factors_str = ", ".join(
                    [f.get("name", "?") for f in top]
                )

        # Risk level
        risk_metrics = context.get("risk_metrics", {})
        risk_level = risk_metrics.get("risk_level", "moderate")

        nl = MARKET_OUTLOOK_TEMPLATE.format(
            regime=regime_name,
            stability=stability,
            positioning=positioning,
            n_positions=n_positions,
            top_factors=top_factors_str,
            risk_level=risk_level,
        )

        recommendations = []
        if stability < 0.3:
            recommendations.append(
                "Low regime stability — consider reducing position sizes"
            )
        if risk_level == "high":
            recommendations.append(
                "Elevated risk detected — review stop losses"
            )

        return CopilotResponse(
            query_type=QueryType.MARKET_OUTLOOK.value,
            natural_language=nl,
            supporting_data={
                "regime": regime,
                "n_positions": n_positions,
                "alpha_status": alpha_status,
                "risk_metrics": risk_metrics,
            },
            confidence=0.7,
            recommendations=recommendations,
        )

    def _handle_risk_assessment(
        self,
        analyzed: AnalyzedQuery,
        context: Dict[str, Any],
    ) -> CopilotResponse:
        """Handle risk assessment queries."""
        risk_metrics = context.get("risk_metrics", {})
        positions = context.get("positions", [])

        var_95 = risk_metrics.get("var_95", 0.0)
        drawdown = risk_metrics.get("max_drawdown", 0.0)
        volatility = risk_metrics.get("volatility", 0.0)

        # Find concentration risk
        top_concentration = "N/A"
        if positions:
            sorted_pos = sorted(
                positions,
                key=lambda p: abs(p.get("unrealized_pnl", 0)),
                reverse=True,
            )
            if sorted_pos:
                top_concentration = (
                    f"{sorted_pos[0].get('symbol', '?')} "
                    f"({sorted_pos[0].get('unrealized_pnl', 0):+,.2f})"
                )

        recommendations = []
        if var_95 > 0.05:
            recommendations.append(
                f"VaR(95%) at {var_95:.2%} — consider reducing leverage"
            )
        if drawdown > 0.15:
            recommendations.append(
                f"Drawdown of {drawdown:.2%} — review risk controls"
            )
        if volatility > 0.5:
            recommendations.append(
                f"High volatility ({volatility:.2%}) — tighten stop losses"
            )

        nl = RISK_TEMPLATE.format(
            var_95=var_95,
            drawdown=drawdown,
            volatility=volatility,
            top_concentration=top_concentration,
            recommendations=" ".join(recommendations) if recommendations
            else "No immediate risk concerns.",
        )

        return CopilotResponse(
            query_type=QueryType.RISK_ASSESSMENT.value,
            natural_language=nl,
            supporting_data=risk_metrics,
            confidence=0.75,
            recommendations=recommendations,
        )

    def _handle_portfolio_status(
        self,
        analyzed: AnalyzedQuery,
        context: Dict[str, Any],
    ) -> CopilotResponse:
        """Handle portfolio status queries."""
        portfolio = context.get("portfolio", {})
        positions = context.get("positions", [])

        portfolio_value = portfolio.get("total_equity", 0.0)
        total_pnl = portfolio.get("total_unrealized_pnl", 0.0)
        total_pnl_pct = portfolio.get("total_unrealized_pnl_pct", 0.0)

        # Compute win rate
        total_trades = len(positions)
        winning_trades = sum(
            1
            for p in positions
            if p.get("unrealized_pnl", 0) > 0
        )
        win_rate = winning_trades / total_trades if total_trades > 0 else 0.0

        # Compute exposure
        exposure = portfolio.get("exposure_pct", 0.0)

        nl = PORTFOLIO_TEMPLATE.format(
            portfolio_value=portfolio_value,
            total_pnl=total_pnl,
            total_pnl_pct=total_pnl_pct,
            win_rate=win_rate,
            total_trades=total_trades,
            exposure=exposure,
        )

        recommendations = []
        if exposure > 0.8:
            recommendations.append(
                "High exposure — consider reducing position sizes"
            )
        if total_pnl_pct < -0.1:
            recommendations.append(
                "Significant drawdown — review strategy performance"
            )

        return CopilotResponse(
            query_type=QueryType.PORTFOLIO_STATUS.value,
            natural_language=nl,
            supporting_data={
                "portfolio": portfolio,
                "positions": positions,
                "win_rate": win_rate,
            },
            confidence=0.8,
            recommendations=recommendations,
        )

    def _handle_position_query(
        self,
        analyzed: AnalyzedQuery,
        context: Dict[str, Any],
    ) -> CopilotResponse:
        """Handle 'Should I take profit on X?' queries."""
        symbol = analyzed.symbols[0] if analyzed.symbols else None

        if not symbol:
            return CopilotResponse(
                query_type=QueryType.POSITION_QUERY.value,
                natural_language=(
                    "I need to know which symbol you're asking about. "
                    "For example: 'Should I take profit on ETH?'"
                ),
                supporting_data={},
                confidence=0.6,
                recommendations=["Specify a symbol in your query"],
            )

        # Get signal explanation for this symbol
        explanation = self._explanation_engine.explain_from_factory(
            symbol,
            alternative_data=context.get("alternative_data"),
            regime=context.get("regime"),
        )

        # Find current position
        positions = context.get("positions", [])
        current_position = None
        for p in positions:
            if p.get("symbol") == symbol:
                current_position = p
                break

        if explanation is None and current_position is None:
            return CopilotResponse(
                query_type=QueryType.POSITION_QUERY.value,
                natural_language=(
                    f"I don't have enough information about {symbol} "
                    "to provide position advice."
                ),
                supporting_data={"symbol": symbol},
                confidence=0.5,
                recommendations=[],
            )

        # Build advice
        nl_parts = [f"Analysis for {symbol}:"]

        if current_position:
            pnl = current_position.get("unrealized_pnl", 0)
            pnl_pct = current_position.get("unrealized_pnl_pct", 0)
            nl_parts.append(
                f"\nCurrent position: {pnl:+,.2f} ({pnl_pct:+.2%})"
            )

        if explanation:
            nl_parts.append(
                f"\nSignal: {explanation.signal.upper()} "
                f"(confidence: {explanation.confidence:.0%})"
            )
            if explanation.top_features:
                top = explanation.top_features[0]
                nl_parts.append(
                    f"Top driver: {top.description} ({top.importance:+.3f})"
                )

        recommendations = []
        if explanation and explanation.signal in ("sell", "strong_sell"):
            recommendations.append(
                f"Signal suggests reducing {symbol} position"
            )
        elif explanation and explanation.signal in ("buy", "strong_buy"):
            recommendations.append(
                f"Signal supports holding {symbol}"
            )
        else:
            recommendations.append(
                f"Mixed signals for {symbol} — maintain current position"
            )

        return CopilotResponse(
            query_type=QueryType.POSITION_QUERY.value,
            natural_language="\n".join(nl_parts),
            supporting_data={
                "symbol": symbol,
                "explanation": explanation.to_dict() if explanation else None,
                "position": current_position,
            },
            confidence=0.7,
            recommendations=recommendations,
        )

    def _handle_general(
        self,
        analyzed: AnalyzedQuery,
        context: Dict[str, Any],
    ) -> CopilotResponse:
        """Handle unrecognized queries."""
        return CopilotResponse(
            query_type=QueryType.GENERAL.value,
            natural_language=(
                "I can help you understand trading signals, market outlook, "
                "portfolio status, and risk assessment. Try asking:\n"
                "- 'Why are we buying BTC?'\n"
                "- 'What's the market outlook?'\n"
                "- 'How is the portfolio doing?'\n"
                "- 'What's our current risk?'\n"
                "- 'Explain the ETH signal'"
            ),
            supporting_data={
                "supported_queries": self._query_analyzer.get_supported_query_types()
            },
            confidence=0.9,
            recommendations=[
                "Try one of the example queries above"
            ],
        )

    def _build_signal_explanation(
        self, explanation: PredictionExplanation
    ) -> str:
        """Build a natural-language explanation from a PredictionExplanation."""
        # Get top 3 factors for the summary
        top_3 = explanation.top_features[:3]
        top_factor_names = ", ".join([f.description for f in top_3])

        # Build regime context string
        regime_str = ""
        if explanation.regime_context:
            regime = explanation.regime_context.get("regime", "unknown")
            regime_str = f"Market regime: {regime}."

        # Use template
        template = SIGNAL_TEMPLATES.get(
            explanation.signal,
            "Signal for {symbol}: {signal} ({confidence:.0%} confidence).",
        )

        return template.format(
            symbol=explanation.symbol,
            signal=explanation.signal,
            confidence=explanation.confidence,
            top_factors=top_factor_names,
            regime_context=regime_str,
        )

    def _build_recommendations(
        self,
        explanation: PredictionExplanation,
        context: Dict[str, Any],
    ) -> List[str]:
        """Build actionable recommendations based on the explanation."""
        recommendations: List[str] = []

        if explanation.signal in ("strong_buy", "buy"):
            recommendations.append(
                f"Consider increasing {explanation.symbol} exposure"
            )
        elif explanation.signal in ("strong_sell", "sell"):
            recommendations.append(
                f"Consider reducing {explanation.symbol} exposure"
            )

        if explanation.confidence < 0.4:
            recommendations.append(
                "Low confidence signal — use smaller position sizes"
            )

        if explanation.similar_setups.get("win_rate") is not None:
            win_rate = explanation.similar_setups["win_rate"]
            if win_rate < 0.4:
                recommendations.append(
                    "Similar setups have underperformed historically — "
                    "exercise caution"
                )

        return recommendations

    def get_recent_responses(
        self, limit: int = 10
    ) -> List[CopilotResponse]:
        """Get recent copilot responses."""
        return self._responses[-limit:]

    def get_status(self) -> Dict[str, Any]:
        """Get engine status."""
        return {
            "total_responses": len(self._responses),
            "has_alpha_factory": self._alpha_factory is not None,
            "explanation_engine_status": self._explanation_engine.get_status(),
        }

    def reset(self) -> None:
        """Reset all stored responses."""
        self._responses.clear()
        self._explanation_engine.reset()

    def _trim_responses(self) -> None:
        """Trim response storage to max_responses."""
        while len(self._responses) > self._max_responses:
            self._responses.pop(0)
