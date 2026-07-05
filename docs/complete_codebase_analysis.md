# Complete Codebase Analysis — Quant Trading System

> **Document Purpose**: Map every file in the codebase to its UI section (Web Dashboard, Admin Panel, Flutter App), explain how folders are grouped, how they communicate, and how the 7-layer architecture connects backend → frontend → admin.

---

## Table of Contents

1. [System Architecture Overview](#1-system-architecture-overview)
2. [Frontend UI Sections & Their Backend Mappings](#2-frontend-ui-sections--their-backend-mappings)
   - [2.1 Web Dashboard (index.html) — 7 Sections, 30+ Tabs](#21-web-dashboard-indexhtml)
   - [2.2 Admin Panel (admin.html) — 6 Sections, 20+ Tabs](#22-admin-panel-adminhtml)
   - [2.3 Flutter Mobile App — 11 Bottom Nav Tabs](#23-flutter-mobile-app)
3. [Backend Layer-by-Layer Code Map](#3-backend-layer-by-layer-code-map)
   - [L0: Data Pipeline](#l0-data-pipeline)
   - [L1: Regime Detection + Strategies](#l1-regime-detection--strategies)
   - [L2: Expectation + Selection](#l2-expectation--selection)
   - [L3: Portfolio + Risk](#l3-portfolio--risk)
   - [L4: Execution](#l4-execution)
   - [L5: Governance](#l5-governance)
   - [L6: Security](#l6-security)
   - [L7: Monitoring](#l7-monitoring)
4. [Cross-Cutting Modules](#4-cross-cutting-modules)
   - [4.1 Prediction Engine](#41-prediction-engine)
   - [4.2 AI Copilot](#42-ai-copilot)
   - [4.3 Alternative Data](#43-alternative-data)
   - [4.4 Alpha Research](#44-alpha-research)
   - [4.5 Market Microstructure](#45-market-microstructure)
   - [4.6 Billing / SaaS](#46-billing--saas)
   - [4.7 Audit & Validation & Optimization](#47-audit--validation--optimization)
5. [API Layer (Routes → Services → Models)](#5-api-layer)
6. [Configuration & Deployment](#6-configuration--deployment)
7. [Data Flow: How Everything Communicates](#7-data-flow)

---

## 1. System Architecture Overview

The system follows a **7-Layer Adaptive Architecture** (L0–L7) with a **FastAPI REST API** on top, serving three frontend surfaces:

```
┌─────────────────────────────────────────────────────────────┐
│                    FRONTEND SURFACES                        │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │ Web Dashboard │  │ Admin Panel  │  │ Flutter Mobile   │  │
│  │ (index.html)  │  │ (admin.html) │  │ App (main.dart)  │  │
│  └──────┬───────┘  └──────┬───────┘  └────────┬─────────┘  │
│         │                 │                    │            │
└─────────┼─────────────────┼────────────────────┼────────────┘
          │                 │                    │
          ▼                 ▼                    ▼
┌─────────────────────────────────────────────────────────────┐
│              FASTAPI REST API (server.py)                    │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  Routes (30+) → Services (22) → Models (18)         │   │
│  │  Middleware: JWT Auth, RBAC, CORS                   │   │
│  │  WebSocket: Real-time market data, alerts           │   │
│  └──────────────────────┬───────────────────────────────┘   │
└─────────────────────────┼───────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│              BACKEND ENGINE (7-Layer Architecture)           │
│                                                              │
│  L7: MONITORING ─── AlertManager, HealthCheck, Metrics, Logs │
│  L6: SECURITY ───── AuditLogger, Reconciliation, DR, Vault   │
│  L5: GOVERNANCE ─── ModelRegistry, MetaDrift, KillSwitch     │
│  L4: EXECUTION ──── OrderManager, ExchangeClient, Algos      │
│  L3: PORTFOLIO ──── Allocator, RiskEngine, RiskGovernor      │
│  L2: EXPECTATION ── DriftEngine, CrowdingDetector, CondModel │
│  L1: REGIME+STRAT ─ BayesianGMM, 9 Strategies, Selector      │
│  L0: DATA ───────── Ingestion, Quality, Features, Storage    │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Frontend UI Sections & Their Backend Mappings

### 2.1 Web Dashboard (index.html)

**File**: [`quant-system/src/api/static/index.html`](quant-system/src/api/static/index.html:1) (2902 lines)

The dashboard has a **landing page** + **7 sidebar sections** with **30+ tabs**:

#### Section 1: Overview
| Tab | Backend Route | Engine Components Used |
|-----|--------------|----------------------|
| **Dashboard** | `GET /api/v1/markets/overview` | CoinGecko API, Binance API |
| **Live Chart** | `GET /api/v1/predictions` | StrategySelector, DriftEngine, EnsembleEngine, Calibrator, ContinuousLearner |
| **Market Scanner** | `GET /api/v1/market-scanner` | Simulated data (20 symbols) |
| **Portfolio** | `GET /api/v1/portfolio` | Allocator, PositionManager |
| **Positions** | `GET /api/v1/positions` | PositionManager |
| **Risk** | `GET /api/v1/risk/check` | RiskGovernor, RiskEngine |

#### Section 2: Trading
| Tab | Backend Route | Engine Components Used |
|-----|--------------|----------------------|
| **Strategy Center** | `GET /api/v1/strategies` | StrategySelector, DriftEngine, RotationEngine, PositionManager |
| **Execution** | `GET /api/v1/execution/metrics` | RiskEngine, KellySizing |
| **Orders** | `GET /api/v1/orders/open` | OrderManager |
| **Paper Trading** | `GET /api/v1/paper-trading/account` | PaperTradingManager |

#### Section 3: Intelligence
| Tab | Backend Route | Engine Components Used |
|-----|--------------|----------------------|
| **AI Predictions** | `GET /api/v1/predictions` | EnsembleEngine, ContinuousLearner, Calibrator |
| **AI Copilot** | `POST /api/v1/copilot/ask` | CopilotEngine, QueryAnalyzer, ExplanationEngine |
| **XAI** | `GET /api/v1/xai/explanations` | ExplanationEngine, AlphaFactory |
| **Sentiment** | `GET /api/v1/sentiment/summary` | SocialSentimentCollector, SentimentService |
| **On-Chain** | `GET /api/v1/onchain/summary` | OnChainMetricsCollector |
| **Whale Tracking** | `GET /api/v1/whale/alerts` | WhaleTracker, OnChainMetricsCollector |
| **News** | `GET /api/v1/news/headlines` | NewsIntelligence |
| **Economic Calendar** | `GET /api/v1/calendar/upcoming` | EconomicCalendar |
| **Macro Data** | `GET /api/v1/markets/macro` | MacroDataCollector |

#### Section 4: Portfolio
| Tab | Backend Route | Engine Components Used |
|-----|--------------|----------------------|
| **Portfolio Health** | `GET /api/v1/health-score` | PortfolioHealthScore, Allocator, RiskEngine |
| **Allocation** | `GET /api/v1/portfolio/allocation` | Allocator |
| **Trade Journal** | `GET /api/v1/journal/open` | TradeJournal |
| **Reports** | `GET /api/v1/reports/generate` | Aggregated from Portfolio, Journal, Risk |

#### Section 5: Automation
| Tab | Backend Route | Engine Components Used |
|-----|--------------|----------------------|
| **Alerts** | `GET /api/v1/alerts` | AlertManager |
| **Webhooks** | `POST /api/v1/webhooks/endpoints` | WebhookEngine |
| **Copy Trading** | `GET /api/v1/copy-trading/providers` | CopyTradingEngine |
| **Backtest** | `POST /api/v1/backtest/run` | AlphaBacktestEngine, WalkForwardValidator |

#### Section 6: Reports & Community
| Tab | Backend Route | Engine Components Used |
|-----|--------------|----------------------|
| **Marketplace** | `GET /api/v1/marketplace/strategies` | In-memory store + RevenueSharingEngine |
| **Team** | `GET /api/v1/teams` | TeamCollaborationEngine |
| **Billing** | `POST /api/v1/billing/subscriptions` | SubscriptionManager, CryptoPaymentGateway |
| **Revenue** | `GET /api/v1/revenue/split` | RevenueSharingEngine |

#### Section 7: Account
| Tab | Backend Route | Engine Components Used |
|-----|--------------|----------------------|
| **Profile** | `GET /api/v1/auth/me` | AuthService, UserService |
| **Settings** | `PUT /api/v1/auth/settings` | UserService |
| **API Keys** | `POST /api/v1/auth/api-keys` | AuthService |
| **2FA** | `POST /api/v1/auth/2fa/setup` | TOTPManager |
| **Watchlist** | `GET /api/v1/watchlist` | UserService (JSON storage) |

---

### 2.2 Admin Panel (admin.html)

**File**: [`quant-system/src/api/static/admin.html`](quant-system/src/api/static/admin.html:1) (1521 lines)

#### Section 1: Overview
| Tab | Backend Route | Engine Components Used |
|-----|--------------|----------------------|
| **System Health** | `GET /api/v1/health/components` | HealthCheck |
| **Self-Evaluation** | `GET /api/v1/health/dashboard` | All engine components |
| **Audit Log** | `GET /api/v1/admin/audit/log` | AuditLogger |

#### Section 2: Operations
| Tab | Backend Route | Engine Components Used |
|-----|--------------|----------------------|
| **Kill Switch** | `GET /api/v1/control/status` | KillSwitch, RiskGovernor |
| **Paper Trading** | `GET /api/v1/paper-trading/admin/summary` | PaperTradingManager |
| **Users** | `GET /api/v1/auth/admin/users` | UserService, AuthService |
| **Tenants** | `POST /api/v1/tenant/register` | Tenant provisioning (in-memory) |

#### Section 3: AI & Trading
| Tab | Backend Route | Engine Components Used |
|-----|--------------|----------------------|
| **Model Registry** | Via health dashboard | ModelRegistry |
| **Strategy Config** | Via strategies route | StrategySelector |
| **Risk Limits** | `GET /api/v1/risk/limits` | RiskGovernor |

#### Section 4: Infrastructure
| Tab | Backend Route | Engine Components Used |
|-----|--------------|----------------------|
| **QuestDB** | Docker service | TimeSeriesDB |
| **Redis** | Docker service | FeatureStoreManager (online) |
| **MinIO** | Docker service | ObjectStore |
| **Vault** | Docker service | VaultClient |

#### Section 5: Governance
| Tab | Backend Route | Engine Components Used |
|-----|--------------|----------------------|
| **Meta Drift** | Via predictions route | MetaDriftMonitor |
| **Adaptive Control** | Via health dashboard | AdaptiveController |

#### Section 6: Monitoring
| Tab | Backend Route | Engine Components Used |
|-----|--------------|----------------------|
| **Prometheus** | `GET /metrics` (port 8000) | MetricsCollector |
| **Grafana** | Docker service (port 3000) | Grafana dashboards |
| **Logs** | File system | StructuredLogger |

---

### 2.3 Flutter Mobile App — Complete Code Analysis

**Directory**: [`quant-system/flutter_app/`](quant-system/flutter_app/)

**Total Files**: 57 source files across 6 layers

**Architecture Pattern**: Provider (ChangeNotifier state management) → Service (Dio HTTP client) → API (FastAPI backend), with WebSocket for real-time updates.

```
┌─────────────────────────────────────────────────────────────┐
│                    SCREEN LAYER (15 files)                   │
│  LoginScreen  │  DashboardScreen  │  ChartScreen            │
│  RiskScreen   │  AlertsScreen     │  PredictionsScreen      │
│  Strategies   │  NewsScreen       │  AlternativeScreen      │
│  Backtest     │  CopyTradeScreen  │  ControlScreen          │
│  Positions    │  SettingsScreen   │                          │
├─────────────────────────────────────────────────────────────┤
│                   PROVIDER LAYER (14 files)                  │
│  AuthProvider  │  PortfolioProvider  │  PositionProvider     │
│  RiskProvider  │  AlertProvider      │  PredictionProvider   │
│  Strategy     │  BacktestProvider   │  CopyTradeProvider    │
│  NewsProvider │  SentimentProvider  │  OnChainProvider      │
│  ChartProvider│  WebSocketProvider  │                        │
├─────────────────────────────────────────────────────────────┤
│                   SERVICE LAYER (16 files)                   │
│  ApiClient (Dio)  │  AuthService  │  PortfolioService       │
│  PositionService  │  RiskService  │  AlertService           │
│  PredictionSvc    │  StrategySvc  │  BacktestService        │
│  CopyTradeSvc     │  NewsService  │  SentimentService       │
│  OnChainService   │  ChartService │  ControlService         │
│  WebSocketService │                                          │
├─────────────────────────────────────────────────────────────┤
│                    MODEL LAYER (16 files)                    │
│  auth.dart  │  portfolio.dart  │  position.dart              │
│  risk.dart  │  alert.dart      │  prediction.dart            │
│  strategy   │  backtest.dart   │  copy_trade.dart            │
│  news.dart  │  sentiment.dart  │  onchain.dart               │
│  chart.dart │  control.dart    │  health.dart                │
│  websocket.dart │                                          │
├─────────────────────────────────────────────────────────────┤
│                    CONFIG LAYER (2 files)                    │
│  constants.dart  │  theme.dart                               │
├─────────────────────────────────────────────────────────────┤
│                    WIDGET LAYER (9 files)                    │
│  portfolio_card  │  candle_chart  │  alert_item_widget       │
│  position_row    │  risk_gauge    │  strategy_badge          │
│  kill_switch_btn │  error_display │  loading_spinner         │
└─────────────────────────────────────────────────────────────┘
                           │
                    ┌──────┴──────┐
                    │  FastAPI    │
                    │  Backend    │
                    └─────────────┘
```

---

#### 2.3.1 Entry Point & Navigation ([`main.dart`](quant-system/flutter_app/lib/main.dart:1))

**File**: [`quant-system/flutter_app/lib/main.dart`](quant-system/flutter_app/lib/main.dart:1) (385 lines)

**GoRouter Setup** — 11 `StatefulShellRoute` branches + Login + Settings:

```dart
GoRouter createRouter(AuthProvider authProvider) {
  return GoRouter(
    navigatorKey: _rootNavigatorKey,
    initialLocation: '/login',
    refreshListenable: authProvider,
    redirect: (context, state) {
      final isLoggedIn = authProvider.isAuthenticated;
      final isLoginRoute = state.matchedLocation == '/login';
      if (!isLoggedIn && !isLoginRoute) return '/login';
      if (isLoggedIn && isLoginRoute) return '/dashboard';
      return null;
    },
    routes: [
      GoRoute(path: '/login', builder: (_, __) => const LoginScreen()),
      StatefulShellRoute.indexedStack(
        builder: (_, __, navigationShell) => ScaffoldWithNavBar(navigationShell: navigationShell),
        branches: [ /* 11 branches */ ],
      ),
      GoRoute(path: '/settings', builder: ...),
    ],
  );
}
```

**MultiProvider Setup** — 14 ChangeNotifierProviders:

| Provider | Dependency | Refresh Interval |
|----------|-----------|-----------------|
| `AuthProvider` | `auth_service`, `api_client` | On action |
| `PortfolioProvider` | `portfolio_service` | 30s |
| `PositionProvider` | `position_service` | 30s |
| `RiskProvider` | `risk_service` | 30s |
| `AlertProvider` | `alert_service` | 30s |
| `PredictionProvider` | `prediction_service` | 60s |
| `StrategyProvider` | `strategy_service` | 30s |
| `BacktestProvider` | `backtest_service` | 30s |
| `CopyTradeProvider` | `copy_trade_service` | 30s |
| `NewsProvider` | `news_service` | 120s |
| `SentimentProvider` | `sentiment_service` | 120s |
| `OnChainProvider` | `onchain_service` | 120s |
| `WebSocketProvider` | `ws_service` | Persistent |
| `ChartProvider` | `chart_service`, `ws_provider` | 15s |

**Auth Redirect Logic**: `refreshListenable: authProvider` — on auth state change, GoRouter re-evaluates the `redirect` closure. Unauthenticated users are sent to `/login`; authenticated users on `/login` are sent to `/dashboard`.

---

#### 2.3.2 Config Layer (2 files)

##### [`constants.dart`](quant-system/flutter_app/lib/config/constants.dart:1) (139 lines)

Three static classes:

- **`ApiPaths`** — 50+ endpoint path constants organized by domain:
  - `auth`: `/api/v1/auth/login`, `/refresh`, `/logout`, `/me`, `/profile`, `/settings`, `/change-password`, `/api-keys`, `/exchanges`, `/wallet`, `/2fa/*`
  - `portfolio`: `/api/v1/portfolio`, `/holdings`, `/allocation`, `/history`
  - `positions`: `/api/v1/positions`, `/closed`, `/summary`, `/stats`, `/{strategy}`
  - `risk`: `/api/v1/risk/check`, `/limits`, `/status`, `/analytics`
  - `control`: `/api/v1/control/status`, `/kill-switch/*`, `/resume-trading`
  - `predictions`: `/api/v1/predictions`, `/accuracy`
  - `alerts`: `/api/v1/alerts`, `/by-source`, `/summary`, `/create`
  - `health`: `/api/v1/health`, `/components`, `/dashboard`, `/metrics`
  - `charts`: `/api/v1/markets/chart-data`, `/symbols`, `/markets`
  - `strategies`: `/api/v1/strategies/status`, `/toggle`
  - `backtest`: `/api/v1/backtest/run`, `/walk-forward`, `/results`, `/results/{id}`
  - `copy_trading`: `/api/v1/copy-trading/providers`, `/start`, `/stop`, `/my-relations`, `/my-trades`, `/status`
  - `news`: `/api/v1/news/headlines`, `/impact`, `/sentiment`, `/status`
  - `sentiment`: `/api/v1/sentiment/summary`, `/status`, `/trending`, `/analysis`
  - `onchain`: `/api/v1/onchain/summary`, `/metrics`, `/status`
  - `whale`: `/api/v1/whale/alerts`, `/summary`, `/exchange-flows`, `/stablecoin-ratio`, `/status`

- **`StorageKeys`** — FlutterSecureStorage keys: `serverUrl`, `accessToken`, `refreshToken`, `username`, `apiKey`, `apiSecret`

- **`AppConstants`** — Configuration values:
  - `defaultServerUrl`: `http://localhost:8000`
  - `httpTimeout`: 30 seconds
  - `wsReconnectBaseDelay`: 1s, `wsReconnectMaxDelay`: 30s, `wsMaxRetries`: 10
  - `wsHeartbeatInterval`: 30s
  - Refresh intervals: `portfolioRefresh`: 30s, `positionRefresh`: 30s, `riskRefresh`: 30s, `alertRefresh`: 30s, `predictionRefresh`: 60s, `strategyRefresh`: 30s, `backtestRefresh`: 30s, `copyTradeRefresh`: 30s, `newsRefresh`: 120s, `sentimentRefresh`: 120s, `onchainRefresh`: 120s, `chartRefresh`: 15s

##### [`theme.dart`](quant-system/flutter_app/lib/config/theme.dart:1) (151 lines)

- **`AppColors`** — Full dark theme color palette:
  - Background: `#0f0f23` (deep navy), Surface: `#1a1a2e` (dark blue-gray)
  - Accent: `#00d4aa` (teal/green), Accent secondary: `#7c3aed` (purple)
  - Semantic: `success` (#00d4aa), `danger` (#ff4757), `warning` (#ffa502), `info` (#2ed573)
  - Severity: `critical` (#ff4757), `high` (#ff6348), `medium` (#ffa502), `low` (#2ed573)
  - Direction: `long` (#00d4aa), `short` (#ff4757)
  - Text: primary/secondary/muted on dark backgrounds

- **`AppTheme.darkTheme`** — Complete `ThemeData` with dark brightness, custom `AppBarTheme`, `BottomNavigationBarTheme`, `CardTheme`, `InputDecorationTheme`, `ElevatedButtonTheme`, `TextTheme`, `SnackBarTheme`, `DialogTheme`, `DividerTheme`, `ChipTheme`, `SwitchThemeData`

---

#### 2.3.3 Model Layer (16 files)

All models follow the same pattern: Dart classes with `factory fromJson(Map<String, dynamic>)` constructors and `Map<String, dynamic> toJson()` methods.

| File | Key Classes | Key Fields | Lines |
|------|------------|-----------|-------|
| [`auth.dart`](quant-system/flutter_app/lib/models/auth.dart:1) | `LoginRequest`, `TokenResponse`, `RefreshRequest`, `UserInfo` | `accessToken`, `refreshToken`, `requires2fa`, `tempToken`, `email`, `plan` | 85 |
| [`portfolio.dart`](quant-system/flutter_app/lib/models/portfolio.dart:1) | `PortfolioSummary`, `PortfolioHistoryPoint`, `PortfolioHistoryResponse`, `AllocationItem` | `totalEquity`, `totalPnl`, `exposure`, `exposureRatio`, `openPositions`, `netExposure` | 131 |
| [`position.dart`](quant-system/flutter_app/lib/models/position.dart:1) | `PositionItem`, `OpenPositionsResponse`, `ClosedPositionsResponse`, `PositionSummaryResponse` | `id`, `strategy`, `symbol`, `direction`, `size`, `entryPrice`, `currentPrice`, `pnl`, `stopLoss`, `takeProfit` | 112 |
| [`prediction.dart`](quant-system/flutter_app/lib/models/prediction.dart:1) | `PredictionSignal`, `StrategySignal`, `StrategyInfo`, `EnsemblePrediction`, `ModelWeight`, `PredictionAccuracy`, `AccuracyByStrategy`, `DriftMetrics`, `ContinuousLearningStatus`, `SentimentOverview`, `PredictionResponse` | `strategy`, `signal`, `confidence`, `direction`, `ensembleSignal`, `modelWeights`, `accuracy`, `winRate`, `driftDetected`, `learningRate` | 543 |
| [`risk.dart`](quant-system/flutter_app/lib/models/risk.dart:1) | `RiskCheckItem`, `RiskCheckResponse`, `RiskLimitItem`, `RiskLimitsResponse`, `RiskStatusResponse`, `RiskAnalyticsResponse` | `check`, `passed`, `currentValue`, `limit`, `severity`, `isHalted`, `haltReason`, `var95`, `cvar95`, `sharpe` | 313 |
| [`alert.dart`](quant-system/flutter_app/lib/models/alert.dart:1) | `AlertItem`, `AlertsResponse`, `AlertSummaryResponse` | `alertId`, `title`, `message`, `severity`, `source`, `component`, `details`, `timestamp`, `acknowledged` | 117 |
| [`strategy.dart`](quant-system/flutter_app/lib/models/strategy.dart:1) | `StrategyStatus`, `ToggleResponse` | `active`, `pnl`, `winRate`, `sharpe`, `maxDd`, `weight` | 79 |
| [`backtest.dart`](quant-system/flutter_app/lib/models/backtest.dart:1) | `PerformanceMetrics`, `BacktestResult`, `BacktestResultListResponse`, `WalkForwardResult`, `BacktestRunRequest`, `WalkForwardRunRequest` | 27 metrics: `totalReturn`, `sharpeRatio`, `sortinoRatio`, `maxDrawdown`, `winRate`, `profitFactor`, `var95`, `cvar95`, `calmarRatio`, `avgWin`, `avgLoss` | 350 |
| [`copy_trade.dart`](quant-system/flutter_app/lib/models/copy_trade.dart:1) | `SignalProvider`, `ProviderListResponse`, `ProviderDetailResponse`, `CopyRelation`, `CopyTrade`, `CopyTradingStatusResponse` | `name`, `totalFollowers`, `totalPnl`, `winRate`, `sharpeRatio`, `maxDrawdown`, `roi30d`, `roi90d`, `riskScore` | 324 |
| [`news.dart`](quant-system/flutter_app/lib/models/news.dart:1) | `NewsItem`, `MarketImpact`, `AggregateSentimentResponse`, `NewsStatusResponse` | `title`, `source`, `url`, `publishedAt`, `sentiment`, `relevanceScore`, `categories`, `symbols` | 201 |
| [`sentiment.dart`](quant-system/flutter_app/lib/models/sentiment.dart:1) | `SentimentSourceData`, `AssetSentiment`, `SentimentSummaryResponse` | `fearGreedIndex`, `fearGreedLabel`, `overallSentiment`, `assets` | 176 |
| [`onchain.dart`](quant-system/flutter_app/lib/models/onchain.dart:1) | `OnChainMetricRow`, `OnChainSummaryResponse`, `OnChainMetricsListResponse`, `OnChainStatusResponse`, `WhaleAlert`, `WhaleSummaryResponse`, `ExchangeFlowResponse`, `WhaleStatusResponse` | `chain`, `metric`, `value`, `change24h`, `whaleAddress`, `amount`, `symbol`, `exchange`, `flow` | 286 |
| [`chart.dart`](quant-system/flutter_app/lib/models/chart.dart:1) | `Candle`, `ChartDataResponse`, `SymbolsResponse`, `PositionMarker` | `timestamp`, `open`, `high`, `low`, `close`, `volume`, `isBullish`, `range`, `bodySize` | 120 |
| [`control.dart`](quant-system/flutter_app/lib/models/control.dart:1) | `KillSwitchStatus`, `RiskGovernorStatus`, `SystemControlStatus` | `isRunning`, `isHalted`, `killSwitch`, `riskGovernor`, `activeStrategies`, `totalStrategies`, `uptime` | 178 |
| [`health.dart`](quant-system/flutter_app/lib/models/health.dart:1) | `HealthStatus`, `ComponentHealth`, `HealthComponentsResponse` | `status`, `component`, `metrics`, `lastCheck` | 68 |
| [`websocket.dart`](quant-system/flutter_app/lib/models/websocket.dart:1) | `WSMessage`, `WSPortfolioUpdate`, `WSPositionUpdate`, `WSAlertMessage`, `WSRiskUpdate`, `WSConnectionState` enum | `type`, `data`, `timestamp`, `connectionState` (connected/disconnected/reconnecting) | 77 |

---

#### 2.3.4 Service Layer (16 files)

##### Core HTTP Client: [`api_client.dart`](quant-system/flutter_app/lib/services/api_client.dart:1) (211 lines)

- Wraps **Dio** HTTP client with:
  - **JWT Bearer token injection** via `InterceptorsWrapper` on `onRequest`
  - **Auto token refresh** on 401 response: catches 401, calls `/auth/refresh`, retries original request with new token
  - **FlutterSecureStorage** persistence for `accessToken`, `refreshToken`, `serverUrl`, `username`
  - Methods: `get<T>`, `post<T>`, `put<T>`, `delete<T>` — all generic with type casting
  - `setBaseUrl(url)`, `getBaseUrl()`, `setTokens(access, refresh)`, `clearTokens()`, `setUsername(name)`, `getWebSocketUrl()` (replaces `http`/`https` with `ws`/`wss`)
  - Token change callbacks for WebSocket re-authentication

##### Domain Services (15 files)

All follow the same pattern: constructor takes `ApiClient`, methods call `apiClient.get/post/put/delete` with `ApiPaths` constants, return parsed model objects.

| Service File | Methods | Backend Routes |
|-------------|---------|---------------|
| [`auth_service.dart`](quant-system/flutter_app/lib/services/auth_service.dart:1) (62 lines) | `login(serverUrl, apiKey, apiSecret)`, `refreshToken(refreshToken)`, `logout()`, `getUserInfo()` | `POST /auth/login`, `POST /auth/refresh`, `POST /auth/logout`, `GET /auth/me` |
| [`portfolio_service.dart`](quant-system/flutter_app/lib/services/portfolio_service.dart:1) (35 lines) | `getPortfolioSummary()`, `getAllocationReport()`, `getPortfolioHistory(days)` | `GET /portfolio`, `GET /portfolio/allocation`, `GET /portfolio/history` |
| [`position_service.dart`](quant-system/flutter_app/lib/services/position_service.dart:1) (35 lines) | `getOpenPositions()`, `getClosedPositions()`, `getPositionSummary()`, `getPositionsByStrategy(strategy)` | `GET /positions`, `GET /positions/closed`, `GET /positions/summary` |
| [`risk_service.dart`](quant-system/flutter_app/lib/services/risk_service.dart:1) (38 lines) | `runRiskCheck()`, `getRiskLimits()`, `updateRiskLimit(limit)`, `getRiskStatus()`, `getRiskAnalytics()` | `GET /risk/check`, `GET /risk/limits`, `PUT /risk/limits`, `GET /risk/status`, `GET /risk/analytics` |
| [`alert_service.dart`](quant-system/flutter_app/lib/services/alert_service.dart:1) (30 lines) | `getRecentAlerts(limit)`, `getAlertSummary()` | `GET /alerts`, `GET /alerts/summary` |
| [`prediction_service.dart`](quant-system/flutter_app/lib/services/prediction_service.dart:1) (23 lines) | `getPredictions()`, `getAccuracy()` | `GET /predictions`, `GET /predictions/accuracy` |
| [`strategy_service.dart`](quant-system/flutter_app/lib/services/strategy_service.dart:1) (30 lines) | `getStatus()` (returns `Map<String, StrategyStatus>`), `toggle(strategyName, active)` | `GET /strategies/status`, `POST /strategies/toggle` |
| [`backtest_service.dart`](quant-system/flutter_app/lib/services/backtest_service.dart:1) (74 lines) | `runBacktest(request)`, `runWalkForward(request)`, `listResults()`, `getResult(id)`, `deleteResult(id)` | `POST /backtest/run`, `POST /backtest/walk-forward`, `GET /backtest/results`, `DELETE /backtest/results/{id}` |
| [`copy_trade_service.dart`](quant-system/flutter_app/lib/services/copy_trade_service.dart:1) (100 lines) | `listProviders()`, `getProvider(id)`, `startCopying(providerId, copyMode, riskLevel, maxAllocation)`, `stopCopying(relationId)`, `getMyRelations()`, `getMyTrades()`, `getStatus()` | `GET /copy-trading/providers`, `POST /copy-trading/start`, `POST /copy-trading/stop`, `GET /copy-trading/my-relations`, `GET /copy-trading/my-trades` |
| [`news_service.dart`](quant-system/flutter_app/lib/services/news_service.dart:1) (92 lines) | `getHeadlines(symbol, limit)`, `getImpact(symbol, limit)`, `getSentiment(symbol, hours)`, `getStatus()` | `GET /news/headlines`, `GET /news/impact`, `GET /news/sentiment`, `GET /news/status` |
| [`sentiment_service.dart`](quant-system/flutter_app/lib/services/sentiment_service.dart:1) (42 lines) | `getSummary()`, `getStatus()`, `getTrendingSymbols()`, `getAnalysis()` | `GET /sentiment/summary`, `GET /sentiment/status`, `GET /sentiment/trending`, `GET /sentiment/analysis` |
| [`onchain_service.dart`](quant-system/flutter_app/lib/services/onchain_service.dart:1) (101 lines) | `getSummary()`, `getMetrics(chain, metricType)`, `getStatus()`, `getWhaleAlerts(minValue)`, `getWhaleSummary()`, `getExchangeFlows()`, `getStablecoinRatio()`, `getWhaleStatus()` | `GET /onchain/summary`, `GET /onchain/metrics`, `GET /whale/alerts`, `GET /whale/summary`, `GET /whale/exchange-flows`, `GET /whale/stablecoin-ratio` |
| [`chart_service.dart`](quant-system/flutter_app/lib/services/chart_service.dart:1) (33 lines) | `fetchCandles(symbol, timeframe, limit)`, `fetchSymbols()` | `GET /markets/chart-data`, `GET /markets/symbols` |
| [`control_service.dart`](quant-system/flutter_app/lib/services/control_service.dart:1) (42 lines) | `getSystemStatus()`, `triggerKillSwitch(reason)`, `restartSystem()`, `resumeTrading()` | `GET /control/status`, `POST /control/kill-switch/trigger`, `POST /control/kill-switch/restart`, `POST /control/resume-trading` |

##### WebSocket Service: [`websocket_service.dart`](quant-system/flutter_app/lib/services/websocket_service.dart:1) (193 lines)

- **Connection**: `WebSocketChannel.connect(url)` with JWT token as query param
- **Reconnection**: Exponential backoff — `baseDelay * 2^attempt`, capped at `wsReconnectMaxDelay` (30s), up to `wsMaxRetries` (10)
- **Heartbeat**: Timer.periodic every 30s sends `{"type": "ping"}`; expects `{"type": "pong"}` response
- **Message Handling**: StreamSubscription listens on `channel.stream`, parses JSON, dispatches by `type` field:
  - `portfolio_update` → `PortfolioData`
  - `position_update` → `PositionData`
  - `alert` → `AlertData`
  - `risk_update` → `RiskData`
  - `candle_update` → `CandleData`
  - `pong` → heartbeat acknowledgment
- **Channels**: Subscribes to channels on connect: `portfolio`, `positions`, `alerts`, `risk`, `chart`
- **Lifecycle**: `connect()` → `disconnect()` → `dispose()`; auto-reconnect on connection close/error

---

#### 2.3.5 Provider Layer (State Management — 14 files)

All providers extend `ChangeNotifier` and follow the same pattern: auto-refresh via `Timer.periodic` on `startAutoRefresh()`, cancel on `dispose()`. They call their corresponding service methods and `notifyListeners()`.

| File | State Fields | Key Methods | Auto-Refresh Interval |
|------|-------------|-------------|----------------------|
| [`auth_provider.dart`](quant-system/flutter_app/lib/providers/auth_provider.dart:1) (188 lines) | `isLoading`, `isAuthenticated`, `user`, `error`, `token`, `profile`, `apiKeys`, `exchangeConnections`, `walletBalance`, `twoFAStatus` | `login(email, password)`, `register(email, password, name)`, `logout()`, `refreshToken()`, `checkAuth()`, `getProfile()`, `updateProfile()`, `updateSettings()`, `changePassword()`, `listApiKeys()`, `createApiKey()`, `deleteApiKey()`, `addExchange()`, `removeExchange()`, `getWallet()`, `deposit()`, `withdraw()`, `setup2FA()`, `verify2FA()`, `enable2FA()`, `disable2FA()`, `get2FAStatus()` | None (manual only) |
| [`portfolio_provider.dart`](quant-system/flutter_app/lib/providers/portfolio_provider.dart:1) (83 lines) | `isLoading`, `portfolio`, `holdings`, `allocation`, `history`, `error` | `fetchPortfolio()`, `fetchHoldings()`, `fetchAllocation()`, `fetchHistory(days)` | `refreshInterval` (30s) |
| [`position_provider.dart`](quant-system/flutter_app/lib/providers/position_provider.dart:1) (82 lines) | `isLoading`, `openPositions`, `closedPositions`, `summary`, `stats`, `error` | `fetchOpenPositions()`, `fetchClosedPositions()`, `fetchSummary()`, `fetchStats()` | `refreshInterval` (30s) |
| [`risk_provider.dart`](quant-system/flutter_app/lib/providers/risk_provider.dart:1) (82 lines) | `isLoading`, `riskCheck`, `limits`, `analytics`, `error` | `fetchRiskCheck()`, `fetchLimits()`, `updateLimit(key, value)`, `fetchAnalytics()` | `refreshInterval` (30s) |
| [`alert_provider.dart`](quant-system/flutter_app/lib/providers/alert_provider.dart:1) (82 lines) | `isLoading`, `alerts`, `alertsBySource`, `summary`, `error` | `fetchAlerts()`, `fetchAlertsBySource(source)`, `fetchSummary()`, `createAlert(type, severity, source, message)` | `refreshInterval` (30s) |
| [`prediction_provider.dart`](quant-system/flutter_app/lib/providers/prediction_provider.dart:1) (82 lines) | `isLoading`, `predictions`, `accuracy`, `error` | `fetchPredictions()`, `fetchAccuracy()` | `refreshInterval` (30s) |
| [`strategy_provider.dart`](quant-system/flutter_app/lib/providers/strategy_provider.dart:1) (82 lines) | `isLoading`, `strategies`, `error` | `fetchStrategies()`, `toggleStrategy(strategyId, enable)` | `refreshInterval` (30s) |
| [`backtest_provider.dart`](quant-system/flutter_app/lib/providers/backtest_provider.dart:1) (82 lines) | `isLoading`, `results`, `selectedResult`, `error` | `runBacktest(config)`, `runWalkForward(config)`, `listResults()`, `getResult(id)`, `deleteResult(id)` | None (manual only) |
| [`chart_provider.dart`](quant-system/flutter_app/lib/providers/chart_provider.dart:1) (82 lines) | `isLoading`, `candles`, `symbols`, `selectedSymbol`, `selectedTimeframe`, `error` | `fetchCandles(symbol, timeframe, limit)`, `fetchSymbols()`, `setSymbol(symbol)`, `setTimeframe(timeframe)` | `refreshInterval` (30s) |
| [`news_provider.dart`](quant-system/flutter_app/lib/providers/news_provider.dart:1) (82 lines) | `isLoading`, `headlines`, `impact`, `sentiment`, `error` | `fetchHeadlines(symbol, limit)`, `fetchImpact(symbol, limit)`, `fetchSentiment(symbol, hours)` | `refreshInterval` (60s) |
| [`sentiment_provider.dart`](quant-system/flutter_app/lib/providers/sentiment_provider.dart:1) (82 lines) | `isLoading`, `summary`, `trending`, `analysis`, `error` | `fetchSummary()`, `fetchTrending()`, `fetchAnalysis()` | `refreshInterval` (60s) |
| [`copy_trade_provider.dart`](quant-system/flutter_app/lib/providers/copy_trade_provider.dart:1) (82 lines) | `isLoading`, `providers`, `selectedProvider`, `relations`, `myTrades`, `error` | `fetchProviders()`, `fetchProvider(id)`, `startCopying(providerId, ...)`, `stopCopying(relationId)`, `fetchMyRelations()`, `fetchMyTrades()` | `refreshInterval` (30s) |
| [`websocket_provider.dart`](quant-system/flutter_app/lib/providers/websocket_provider.dart:1) (82 lines) | `isConnected`, `lastMessage`, `connectionState`, `error` | `connect()`, `disconnect()`, `sendMessage(msg)`, `getConnectionState()` | N/A (event-driven) |

---

#### 2.3.6 Screen Layer (UI Pages — 15 files)

Each screen is a `StatefulWidget` that uses `context.read<T>()` or `context.watch<T>()` to access providers. Screens are registered in GoRouter's `StatefulShellRoute.indexedStack` branches in [`main.dart`](quant-system/flutter_app/lib/main.dart:1).

| File | Lines | UI Structure | Providers Used | Key Features |
|------|-------|-------------|----------------|--------------|
| [`login_screen.dart`](quant-system/flutter_app/lib/screens/login_screen.dart:1) | ~120 | `Scaffold` → `SingleChildScrollView` → `Form` (email, password, name fields) | `auth_provider` | Login/Register toggle, form validation, error display, auto-navigate on auth |
| [`dashboard_screen.dart`](quant-system/flutter_app/lib/screens/dashboard_screen.dart:1) | ~120 | `Scaffold` → `RefreshIndicator` → `Column` (portfolio card, quick stats) | `portfolio_provider`, `position_provider`, `risk_provider` | Pull-to-refresh, portfolio summary, open positions count, risk status |
| [`chart_screen.dart`](quant-system/flutter_app/lib/screens/chart_screen.dart:1) | ~120 | `Scaffold` → `Column` (symbol selector, timeframe tabs, candle chart) | `chart_provider` | Symbol dropdown, 1m/5m/15m/1h/4h/1d timeframe tabs, `CandleChart` widget |
| [`risk_screen.dart`](quant-system/flutter_app/lib/screens/risk_screen.dart:1) | ~120 | `Scaffold` → `RefreshIndicator` → `Column` (risk gauge, limits list) | `risk_provider` | `RiskGauge` widget, risk limit sliders, analytics display |
| [`alerts_screen.dart`](quant-system/flutter_app/lib/screens/alerts_screen.dart:1) | ~120 | `Scaffold` → `RefreshIndicator` → `ListView` (alert items) | `alert_provider` | Alert list by source filter, `AlertItemWidget`, create alert dialog |
| [`predictions_screen.dart`](quant-system/flutter_app/lib/screens/predictions_screen.dart:1) | ~120 | `Scaffold` → `RefreshIndicator` → `Column` (prediction cards, accuracy) | `prediction_provider` | Prediction direction/confidence/probability cards, accuracy metrics |
| [`strategies_screen.dart`](quant-system/flutter_app/lib/screens/strategies_screen.dart:1) | ~120 | `Scaffold` → `RefreshIndicator` → `ListView` (strategy cards) | `strategy_provider` | `StrategyBadge` widget, toggle enable/disable, status indicators |
| [`news_screen.dart`](quant-system/flutter_app/lib/screens/news_screen.dart:1) | ~120 | `Scaffold` → `RefreshIndicator` → `Column` (headlines, impact, sentiment) | `news_provider` | News headline cards, market impact list, aggregate sentiment |
| [`alternative_screen.dart`](quant-system/flutter_app/lib/screens/alternative_screen.dart:1) | ~120 | `Scaffold` → `RefreshIndicator` → `Column` (sentiment, onchain, whale) | `sentiment_provider`, `onchain_service` (direct) | Sentiment summary, on-chain metrics, whale alerts, exchange flows |
| [`backtest_screen.dart`](quant-system/flutter_app/lib/screens/backtest_screen.dart:1) | ~120 | `Scaffold` → `Column` (config form, results list) | `backtest_provider` | Backtest config inputs, run/walk-forward buttons, results list |
| [`copy_trade_screen.dart`](quant-system/flutter_app/lib/screens/copy_trade_screen.dart:1) | ~120 | `Scaffold` → `RefreshIndicator` → `Column` (providers list, my relations) | `copy_trade_provider` | Provider cards with stats, start/stop copying, my copy trades |
| [`control_screen.dart`](quant-system/flutter_app/lib/screens/control_screen.dart:1) | ~120 | `Scaffold` → `Column` (system status, kill switch, restart) | `control_service` (direct) | System status indicator, `KillSwitchButton` widget, restart/resume buttons |
| [`positions_screen.dart`](quant-system/flutter_app/lib/screens/positions_screen.dart:1) | ~120 | `Scaffold` → `RefreshIndicator` → `Column` (open/closed tabs, summary) | `position_provider` | Tab bar (open/closed), `PositionRow` widget, summary stats |
| [`settings_screen.dart`](quant-system/flutter_app/lib/screens/settings_screen.dart:1) | ~120 | `Scaffold` → `ListView` (profile, security, API keys, exchanges, wallet) | `auth_provider` | Profile edit, change password, 2FA setup, API key management, exchange connections, wallet balance |

---

#### 2.3.7 Widget Layer (Reusable UI Components — 9 files)

| File | Lines | Rendering Logic | Used In |
|------|-------|----------------|---------|
| [`portfolio_card.dart`](quant-system/flutter_app/lib/widgets/portfolio_card.dart:1) | ~80 | `Card` → `Column` (total value, P&L, daily change %, allocation breakdown) | Dashboard Screen |
| [`candle_chart.dart`](quant-system/flutter_app/lib/widgets/candle_chart.dart:1) | ~120 | `CustomPainter` (OHLC candles, volume bars, moving average lines) | Chart Screen |
| [`alert_item_widget.dart`](quant-system/flutter_app/lib/widgets/alert_item_widget.dart:1) | ~60 | `ListTile` (severity icon, source, message, timestamp) | Alerts Screen |
| [`position_row.dart`](quant-system/flutter_app/lib/widgets/position_row.dart:1) | ~60 | `Card` → `Row` (symbol, size, entry price, current price, P&L, actions) | Positions Screen |
| [`risk_gauge.dart`](quant-system/flutter_app/lib/widgets/risk_gauge.dart:1) | ~80 | `CustomPainter` (semi-circular gauge, color gradient green→yellow→red) | Risk Screen |
| [`strategy_badge.dart`](quant-system/flutter_app/lib/widgets/strategy_badge.dart:1) | ~40 | `Container` (colored badge with strategy name, active/inactive status) | Strategies Screen |
| [`kill_switch_button.dart`](quant-system/flutter_app/lib/widgets/kill_switch_button.dart:1) | ~50 | `ElevatedButton` (red, confirmation dialog, triggers POST /kill-switch/trigger) | Control Screen |
| [`error_display.dart`](quant-system/flutter_app/lib/widgets/error_display.dart:1) | ~30 | `Column` (error icon, message text, retry button) | All Screens |
| [`loading_spinner.dart`](quant-system/flutter_app/lib/widgets/loading_spinner.dart:1) | ~20 | `Center` → `CircularProgressIndicator` | All Screens |

---

#### 2.3.8 Flutter Data Flow

**HTTP Request Flow:**
```
Screen (user action)
  → Provider.fetchXxx() [sets isLoading=true, notifyListeners()]
    → Service.getXxx() [calls api_client.get/post/put/delete()]
      → ApiClient._request() [Dio: injects Bearer token, sends request]
        → FastAPI Backend [processes request, returns JSON]
      ← ApiClient [parses response, returns model]
    ← Service [returns typed model]
  ← Provider [sets state, isLoading=false, notifyListeners()]
← Screen [rebuilds via Consumer/context.watch]
```

**WebSocket Real-Time Flow:**
```
WebSocketService.connect()
  → WebSocketChannel.connect(ws://host/ws?token=JWT)
  → StreamSubscription listens on channel.stream
  → On message: parse JSON, dispatch by type
  → WebSocketProvider receives data, updates state, notifyListeners()
  → Screens rebuild with real-time data
```

**Auto-Refresh Pattern:**
```
Provider.startAutoRefresh()
  → Timer.periodic(Duration(seconds: refreshInterval))
  → Each tick: call fetchXxx() → update state → notifyListeners()
Provider.dispose()
  → timer.cancel()
```

---

#### 2.3.9 Flutter File Count Summary

| Layer | Directory | File Count |
|-------|-----------|-----------|
| Entry Point | `lib/main.dart` | 1 |
| Config | `lib/config/` | 2 |
| Models | `lib/models/` | 16 |
| Services | `lib/services/` | 16 |
| Providers | `lib/providers/` | 14 |
| Screens | `lib/screens/` | 15 |
| Widgets | `lib/widgets/` | 9 |
| **Total** | | **73** (incl. pubspec.yaml) |

---

---

#### 2.3.6 Screen Layer (UI Pages — 15 files)

Each screen is a `StatefulWidget` that uses `context.read<T>()` or `context.watch<T>()` to access providers. Screens are registered in GoRouter's `StatefulShellRoute.indexedStack` branches in [`main.dart`](quant-system/flutter_app/lib/main.dart:1).

| File | Lines | UI Structure | Providers Used | Key Features |
|------|-------|-------------|----------------|--------------|
| [`login_screen.dart`](quant-system/flutter_app/lib/screens/login_screen.dart:1) | ~120 | `Scaffold` → `SingleChildScrollView` → `Form` (email, password, name fields) | `auth_provider` | Login/Register toggle, form validation, error display, auto-navigate on auth |
| [`dashboard_screen.dart`](quant-system/flutter_app/lib/screens/dashboard_screen.dart:1) | ~120 | `Scaffold` → `RefreshIndicator` → `Column` (portfolio card, quick stats) | `portfolio_provider`, `position_provider`, `risk_provider` | Pull-to-refresh, portfolio summary, open positions count, risk status |
| [`chart_screen.dart`](quant-system/flutter_app/lib/screens/chart_screen.dart:1) | ~120 | `Scaffold` → `Column` (symbol selector, timeframe tabs, candle chart) | `chart_provider` | Symbol dropdown, 1m/5m/15m/1h/4h/1d timeframe tabs, `CandleChart` widget |
| [`risk_screen.dart`](quant-system/flutter_app/lib/screens/risk_screen.dart:1) | ~120 | `Scaffold` → `RefreshIndicator` → `Column` (risk gauge, limits list) | `risk_provider` | `RiskGauge` widget, risk limit sliders, analytics display |
| [`alerts_screen.dart`](quant-system/flutter_app/lib/screens/alerts_screen.dart:1) | ~120 | `Scaffold` → `RefreshIndicator` → `ListView` (alert items) | `alert_provider` | Alert list by source filter, `AlertItemWidget`, create alert dialog |
| [`predictions_screen.dart`](quant-system/flutter_app/lib/screens/predictions_screen.dart:1) | ~120 | `Scaffold` → `RefreshIndicator` → `Column` (prediction cards, accuracy) | `prediction_provider` | Prediction direction/confidence/probability cards, accuracy metrics |
| [`strategies_screen.dart`](quant-system/flutter_app/lib/screens/strategies_screen.dart:1) | ~120 | `Scaffold` → `RefreshIndicator` → `ListView` (strategy cards) | `strategy_provider` | `StrategyBadge` widget, toggle enable/disable, status indicators |
| [`news_screen.dart`](quant-system/flutter_app/lib/screens/news_screen.dart:1) | ~120 | `Scaffold` → `RefreshIndicator` → `Column` (headlines, impact, sentiment) | `news_provider` | News headline cards, market impact list, aggregate sentiment |
| [`alternative_screen.dart`](quant-system/flutter_app/lib/screens/alternative_screen.dart:1) | ~120 | `Scaffold` → `RefreshIndicator` → `Column` (sentiment, onchain, whale) | `sentiment_provider`, `onchain_service` (direct) | Sentiment summary, on-chain metrics, whale alerts, exchange flows |
| [`backtest_screen.dart`](quant-system/flutter_app/lib/screens/backtest_screen.dart:1) | ~120 | `Scaffold` → `Column` (config form, results list) | `backtest_provider` | Backtest config inputs, run/walk-forward buttons, results list |
| [`copy_trade_screen.dart`](quant-system/flutter_app/lib/screens/copy_trade_screen.dart:1) | ~120 | `Scaffold` → `RefreshIndicator` → `Column` (providers list, my relations) | `copy_trade_provider` | Provider cards with stats, start/stop copying, my copy trades |
| [`control_screen.dart`](quant-system/flutter_app/lib/screens/control_screen.dart:1) | ~120 | `Scaffold` → `Column` (system status, kill switch, restart) | `control_service` (direct) | System status indicator, `KillSwitchButton` widget, restart/resume buttons |
| [`positions_screen.dart`](quant-system/flutter_app/lib/screens/positions_screen.dart:1) | ~120 | `Scaffold` → `RefreshIndicator` → `Column` (open/closed tabs, summary) | `position_provider` | Tab bar (open/closed), `PositionRow` widget, summary stats |
| [`settings_screen.dart`](quant-system/flutter_app/lib/screens/settings_screen.dart:1) | ~120 | `Scaffold` → `ListView` (profile, security, API keys, exchanges, wallet) | `auth_provider` | Profile edit, change password, 2FA setup, API key management, exchange connections, wallet balance |

---

#### 2.3.7 Widget Layer (Reusable UI Components — 9 files)

| File | Lines | Rendering Logic | Used In |
|------|-------|----------------|---------|
| [`portfolio_card.dart`](quant-system/flutter_app/lib/widgets/portfolio_card.dart:1) | ~80 | `Card` → `Column` (total value, P&L, daily change %, allocation breakdown) | Dashboard Screen |
| [`candle_chart.dart`](quant-system/flutter_app/lib/widgets/candle_chart.dart:1) | ~120 | `CustomPainter` (OHLC candles, volume bars, moving average lines) | Chart Screen |
| [`alert_item_widget.dart`](quant-system/flutter_app/lib/widgets/alert_item_widget.dart:1) | ~60 | `ListTile` (severity icon, source, message, timestamp) | Alerts Screen |
| [`position_row.dart`](quant-system/flutter_app/lib/widgets/position_row.dart:1) | ~60 | `Card` → `Row` (symbol, size, entry price, current price, P&L, actions) | Positions Screen |
| [`risk_gauge.dart`](quant-system/flutter_app/lib/widgets/risk_gauge.dart:1) | ~80 | `CustomPainter` (semi-circular gauge, color gradient green→yellow→red) | Risk Screen |
| [`strategy_badge.dart`](quant-system/flutter_app/lib/widgets/strategy_badge.dart:1) | ~40 | `Container` (colored badge with strategy name, active/inactive status) | Strategies Screen |
| [`kill_switch_button.dart`](quant-system/flutter_app/lib/widgets/kill_switch_button.dart:1) | ~50 | `ElevatedButton` (red, confirmation dialog, triggers POST /kill-switch/trigger) | Control Screen |
| [`error_display.dart`](quant-system/flutter_app/lib/widgets/error_display.dart:1) | ~30 | `Column` (error icon, message text, retry button) | All Screens |
| [`loading_spinner.dart`](quant-system/flutter_app/lib/widgets/loading_spinner.dart:1) | ~20 | `Center` → `CircularProgressIndicator` | All Screens |

---

#### 2.3.8 Flutter Data Flow

**HTTP Request Flow:**
```
Screen (user action)
  → Provider.fetchXxx() [sets isLoading=true, notifyListeners()]
    → Service.getXxx() [calls api_client.get/post/put/delete()]
      → ApiClient._request() [Dio: injects Bearer token, sends request]
        → FastAPI Backend [processes request, returns JSON]
      ← ApiClient [parses response, returns model]
    ← Service [returns typed model]
  ← Provider [sets state, isLoading=false, notifyListeners()]
← Screen [rebuilds via Consumer/context.watch]
```

**WebSocket Real-Time Flow:**
```
WebSocketService.connect()
  → WebSocketChannel.connect(ws://host/ws?token=JWT)
  → StreamSubscription listens on channel.stream
  → On message: parse JSON, dispatch by type
  → WebSocketProvider receives data, updates state, notifyListeners()
  → Screens rebuild with real-time data
```

**Auto-Refresh Pattern:**
```
Provider.startAutoRefresh()
  → Timer.periodic(Duration(seconds: refreshInterval))
  → Each tick: call fetchXxx() → update state → notifyListeners()
Provider.dispose()
  → timer.cancel()
```

---

#### 2.3.9 Flutter File Count Summary

| Layer | Directory | File Count |
|-------|-----------|-----------|
| Entry Point | `lib/main.dart` | 1 |
| Config | `lib/config/` | 2 |
| Models | `lib/models/` | 16 |
| Services | `lib/services/` | 16 |
| Providers | `lib/providers/` | 14 |
| Screens | `lib/screens/` | 15 |
| Widgets | `lib/widgets/` | 9 |
| **Total** | | **73** (incl. pubspec.yaml) |

---