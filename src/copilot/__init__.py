"""
AI Trading Copilot Package
==========================
Natural-language trading explanations, SHAP-based feature attribution,
intelligent query answering, whale tracking, news intelligence,
portfolio health scoring, trade journaling, and economic calendar.
"""

from copilot.explanation_engine import (
    FeatureAttribution,
    PredictionExplanation,
    ExplanationEngine,
)
from copilot.copilot_engine import (
    CopilotResponse,
    CopilotEngine,
)
from copilot.query_analyzer import (
    QueryType,
    AnalyzedQuery,
    QueryAnalyzer,
)
from copilot.whale_tracker import (
    AlertType,
    WhaleAlert,
    WhaleSummary,
    WhaleTracker,
)
from copilot.news_intelligence import (
    NewsItem,
    MarketImpactScore,
    NewsIntelligence,
)
from copilot.portfolio_health import (
    HealthDimension,
    PortfolioHealthResult,
    PortfolioHealthScore,
)
from copilot.trade_journal import (
    TradeEntry,
    JournalSummary,
    TradeJournal,
)
from copilot.economic_calendar import (
    EventImportance,
    EventCategory,
    EconomicEvent,
    EventRiskAssessment,
    EconomicCalendar,
)

__all__ = [
    "FeatureAttribution",
    "PredictionExplanation",
    "ExplanationEngine",
    "CopilotResponse",
    "CopilotEngine",
    "QueryType",
    "AnalyzedQuery",
    "QueryAnalyzer",
    "AlertType",
    "WhaleAlert",
    "WhaleSummary",
    "WhaleTracker",
    "NewsItem",
    "MarketImpactScore",
    "NewsIntelligence",
    "HealthDimension",
    "PortfolioHealthResult",
    "PortfolioHealthScore",
    "TradeEntry",
    "JournalSummary",
    "TradeJournal",
    "EventImportance",
    "EventCategory",
    "EconomicEvent",
    "EventRiskAssessment",
    "EconomicCalendar",
]
