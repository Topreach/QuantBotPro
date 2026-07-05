"""
Query Analyzer
==============
Analyzes user natural-language queries and routes them to the appropriate
context handler. Supports queries about trading decisions, market outlook,
risk assessment, and portfolio status.

Key Concepts:
- QueryType: Enum of supported query categories
- AnalyzedQuery: Structured representation of a parsed query
- QueryAnalyzer: Routes queries to the right handler
"""

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


class QueryType(Enum):
    """Types of queries the copilot can handle."""

    WHY_BUY = "why_buy"  # "Why are we buying BTC?"
    WHY_SELL = "why_sell"  # "Why did we sell ETH?"
    MARKET_OUTLOOK = "market_outlook"  # "What's the market outlook?"
    RISK_ASSESSMENT = "risk_assessment"  # "What's our current risk?"
    SIGNAL_EXPLANATION = "signal_explanation"  # "Explain the BTC signal"
    PORTFOLIO_STATUS = "portfolio_status"  # "How is the portfolio doing?"
    POSITION_QUERY = "position_query"  # "Should I take profit on ETH?"
    GENERAL = "general"  # Unrecognized query


# Keywords that indicate query type
BUY_KEYWORDS: Set[str] = {
    "buy", "bought", "buying", "long", "enter", "entry", "open position",
}

SELL_KEYWORDS: Set[str] = {
    "sell", "sold", "selling", "short", "exit", "close", "take profit",
    "cut loss", "stop loss",
}

MARKET_KEYWORDS: Set[str] = {
    "market", "outlook", "trend", "direction", "sentiment", "mood",
    "overall", "general", "macro",
}

RISK_KEYWORDS: Set[str] = {
    "risk", "danger", "exposure", "drawdown", "var", "volatility",
    "stress", "scenario",
}

SIGNAL_KEYWORDS: Set[str] = {
    "signal", "explain", "why", "reason", "driver", "factor",
    "contribution", "attribution",
}

PORTFOLIO_KEYWORDS: Set[str] = {
    "portfolio", "pnl", "profit", "loss", "performance", "return",
    "equity", "balance", "value",
}

POSITION_KEYWORDS: Set[str] = {
    "position", "holding", "allocation", "weight", "exposure",
    "concentration", "diversify",
}


@dataclass
class AnalyzedQuery:
    """Structured representation of a parsed user query."""

    raw_query: str
    query_type: QueryType
    symbols: List[str]  # Extracted symbol mentions
    confidence: float  # How confident we are in the classification
    context_hints: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_query": self.raw_query,
            "query_type": self.query_type.value,
            "symbols": self.symbols,
            "confidence": self.confidence,
            "context_hints": self.context_hints,
        }


# Common symbol mappings
SYMBOL_ALIASES: Dict[str, str] = {
    "bitcoin": "BTC",
    "btc": "BTC",
    "ethereum": "ETH",
    "eth": "ETH",
    "solana": "SOL",
    "sol": "SOL",
    "cardano": "ADA",
    "ada": "ADA",
    "ripple": "XRP",
    "xrp": "XRP",
    "polkadot": "DOT",
    "dot": "DOT",
    "avalanche": "AVAX",
    "avax": "AVAX",
    "dogecoin": "DOGE",
    "doge": "DOGE",
    "chainlink": "LINK",
    "link": "LINK",
    "polygon": "MATIC",
    "matic": "MATIC",
}


class QueryAnalyzer:
    """
    Analyzes user queries and routes them to the appropriate handler.

    Uses keyword matching and pattern recognition to classify queries
    and extract relevant symbols and context.
    """

    def __init__(self) -> None:
        logger.info("QueryAnalyzer initialized")

    def analyze(self, query: str) -> AnalyzedQuery:
        """
        Analyze a user query and return a structured representation.

        Args:
            query: The raw user query string

        Returns:
            An AnalyzedQuery with type classification and extracted entities
        """
        query_lower = query.lower().strip()

        # Extract symbols
        symbols = self._extract_symbols(query_lower)

        # Classify query type
        query_type, confidence = self._classify_query(query_lower)

        # Extract context hints
        context_hints = self._extract_context_hints(query_lower, query_type)

        return AnalyzedQuery(
            raw_query=query,
            query_type=query_type,
            symbols=symbols,
            confidence=confidence,
            context_hints=context_hints,
        )

    def _classify_query(self, query: str) -> tuple:
        """Classify the query type based on keyword analysis."""
        scores: Dict[QueryType, float] = {qt: 0.0 for qt in QueryType}

        # Score each query type based on keyword matches
        scores[QueryType.WHY_BUY] = self._score_keywords(query, BUY_KEYWORDS)
        scores[QueryType.WHY_SELL] = self._score_keywords(query, SELL_KEYWORDS)
        scores[QueryType.MARKET_OUTLOOK] = self._score_keywords(
            query, MARKET_KEYWORDS
        )
        scores[QueryType.RISK_ASSESSMENT] = self._score_keywords(
            query, RISK_KEYWORDS
        )
        scores[QueryType.SIGNAL_EXPLANATION] = self._score_keywords(
            query, SIGNAL_KEYWORDS
        )
        scores[QueryType.PORTFOLIO_STATUS] = self._score_keywords(
            query, PORTFOLIO_KEYWORDS
        )
        scores[QueryType.POSITION_QUERY] = self._score_keywords(
            query, POSITION_KEYWORDS
        )

        # Check for "why" questions about buying/selling
        if re.search(r"\bwhy\b.*\b(buy|bought|buying|enter|long)\b", query):
            scores[QueryType.WHY_BUY] += 3.0

        if re.search(r"\bwhy\b.*\b(sell|sold|selling|exit|close|short)\b", query):
            scores[QueryType.WHY_SELL] += 3.0

        # Check for "should I" questions
        if re.search(r"\bshould\s+i\b", query):
            if re.search(r"\b(take profit|sell|exit|close)\b", query):
                scores[QueryType.POSITION_QUERY] += 2.0
            elif re.search(r"\b(buy|enter|long|open)\b", query):
                scores[QueryType.WHY_BUY] += 2.0

        # Check for explanation requests
        if re.search(r"\b(explain|why|reason|how)\b", query):
            scores[QueryType.SIGNAL_EXPLANATION] += 1.0

        # Get the best match
        best_type = max(scores, key=scores.get)
        best_score = scores[best_type]

        # Normalize confidence
        max_possible = max(sum(scores.values()), 1.0)
        confidence = min(best_score / max_possible if max_possible > 0 else 0.0, 1.0)

        # If no clear match, default to GENERAL
        if best_score < 0.5:
            return QueryType.GENERAL, 0.3

        return best_type, confidence

    def _score_keywords(self, query: str, keywords: Set[str]) -> float:
        """Score a query against a set of keywords."""
        score = 0.0
        for keyword in keywords:
            if keyword in query:
                score += 1.0
        return score

    def _extract_symbols(self, query: str) -> List[str]:
        """Extract trading symbol mentions from the query."""
        found: List[str] = []

        # Check for common symbol patterns (e.g., BTC/USDT, BTCUSDT)
        symbol_patterns = re.findall(r"\b([A-Za-z]+)/?[A-Za-z]*\b", query)
        for token in symbol_patterns:
            token_lower = token.lower()
            if token_lower in SYMBOL_ALIASES:
                symbol = SYMBOL_ALIASES[token_lower]
                if symbol not in found:
                    found.append(symbol)

        return found

    def _extract_context_hints(
        self, query: str, query_type: QueryType
    ) -> Dict[str, Any]:
        """Extract additional context hints from the query."""
        hints: Dict[str, Any] = {}

        # Check for time references
        if re.search(r"\b(today|now|current)\b", query):
            hints["timeframe"] = "current"
        elif re.search(r"\b(yesterday|past|recent)\b", query):
            hints["timeframe"] = "recent"
        elif re.search(r"\b(future|next|upcoming|will)\b", query):
            hints["timeframe"] = "forward_looking"

        # Check for specific metric requests
        if re.search(r"\b(confidence|sure|certain)\b", query):
            hints["needs_confidence"] = True

        if re.search(r"\b(return|profit|pnl)\b", query):
            hints["needs_performance"] = True

        if re.search(r"\b(risk|danger|safe)\b", query):
            hints["needs_risk"] = True

        return hints

    def get_supported_query_types(self) -> List[Dict[str, str]]:
        """Get a list of supported query types with descriptions."""
        return [
            {
                "type": QueryType.WHY_BUY.value,
                "description": "Explains why the system is buying a symbol",
                "example": "Why are we buying BTC?",
            },
            {
                "type": QueryType.WHY_SELL.value,
                "description": "Explains why the system sold a symbol",
                "example": "Why did we sell ETH?",
            },
            {
                "type": QueryType.MARKET_OUTLOOK.value,
                "description": "Provides overall market sentiment and direction",
                "example": "What's the market outlook?",
            },
            {
                "type": QueryType.RISK_ASSESSMENT.value,
                "description": "Assesses current portfolio risk",
                "example": "What's our current risk level?",
            },
            {
                "type": QueryType.SIGNAL_EXPLANATION.value,
                "description": "Explains the factors behind a trading signal",
                "example": "Explain the BTC signal",
            },
            {
                "type": QueryType.PORTFOLIO_STATUS.value,
                "description": "Reports portfolio performance and status",
                "example": "How is the portfolio doing?",
            },
            {
                "type": QueryType.POSITION_QUERY.value,
                "description": "Advises on position management decisions",
                "example": "Should I take profit on ETH?",
            },
        ]
