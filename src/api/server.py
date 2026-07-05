"""
FastAPI Server
==============
Main application factory and entry point for the REST API.

Thin entry point that delegates to focused modules:
- api/bootstrap.py: engine component initialization
- api/prediction_loop.py: background prediction tick
- api/startup.py: exchange balance fetching and startup helpers
"""

import asyncio
import logging
import os
import time
import warnings
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

# Suppress benign NumPy RuntimeWarnings from rolling window operations
# on data with insufficient history (e.g., "Mean of empty slice",
# "invalid value encountered in scalar divide").
warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning, module="numpy")
warnings.filterwarnings("ignore", message="invalid value encountered in scalar divide", category=RuntimeWarning, module="numpy")

# Load .env file before any config is read so API keys are available
load_dotenv()

from api.config import api_config
from api.middleware import JWTAuthMiddleware, setup_error_handlers, setup_middleware
from api.routes import (
    auth,
    portfolio,
    positions,
    risk,
    control,
    alerts,
    health,
    copilot,
    whale,
    news,
    health_score,
    journal,
    calendar,
    public,
    webhooks,
    billing,
    reports,
    predictions,
    execution,
    strategies,
    marketplace,
    copy_trading,
    team_collaboration,
    xai,
    market_scanner,
    tenant_provisioning,
    revenue,
    sentiment,
    onchain,
    watchlist,
    markets,
    orders,
    backtest,
    community,
    notifications,
    paper_trading,
)
from api.websocket.manager import WebSocketManager, handle_websocket
from api.bootstrap import _init_engine_components
from api.prediction_loop import _run_prediction_tick, _background_prediction_loop
from api.startup import _fetch_exchange_balances

logger = logging.getLogger(__name__)

# Global WebSocket manager
ws_manager = WebSocketManager()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    """Application lifespan handler for startup/shutdown events."""
    logger.info(f"Starting API server on {api_config.host}:{api_config.port}")
    logger.info(f"Environment: {'debug' if api_config.debug else 'production'}")

    # Startup
    import time
    app.state.start_time = time.time()

    # Initialize KeyManager for secure credential handling
    from security.key_manager import KeyManager
    from api.services.user_service import set_key_manager
    key_manager = KeyManager()
    app.state.key_manager = key_manager
    set_key_manager(key_manager)

    _init_engine_components(app)
    await ws_manager.start()
    logger.info("WebSocket manager started")

    # Eagerly initialize OpenAI copilot singleton so it's ready on first request
    openai_api_key = getattr(app.state, "openai_api_key", None)
    openai_model = getattr(app.state, "openai_model", None)
    if openai_api_key:
        try:
            from api.services.copilot_service import get_openai_copilot
            get_openai_copilot(
                alpha_factory=app.state.alpha_factory,
                openai_api_key=openai_api_key,
                openai_model=openai_model,
            )
            logger.info(
                "OpenAI copilot eagerly initialized (model=%s)",
                openai_model or "gpt-4o-mini",
            )
        except Exception as e:
            logger.warning(
                "OpenAI copilot eager initialization failed: %s. "
                "Will initialize lazily on first request.",
                str(e),
            )
    else:
        logger.info(
            "OpenAI API key not available — copilot will use template-based responses. "
            "Set OPENAI_API_KEY environment variable to enable AI-powered responses."
        )

    # Seed demo user if no users exist (persistent across restarts)
    from api.services.user_service import seed_demo_user
    demo = seed_demo_user()
    if demo:
        logger.info(
            "Demo account ready — email: %s, password: %s",
            demo["email"],
            demo["password"],
        )

    try:
        exchange_balance = await _fetch_exchange_balances(app)
        if exchange_balance > 0:
            app.state.initial_capital = exchange_balance
            app.state.current_equity = exchange_balance
            logger.info(
                f"Using real exchange balance as trading capital: "
                f"{exchange_balance:,.2f} USDT "
                f"(config default was {app.state.initial_capital:,.2f} USDT)"
            )
    except Exception as e:
        logger.warning(f"Exchange balance fetch failed, using config default: {e}")

    prediction_task = asyncio.create_task(_background_prediction_loop(app))
    logger.info("Background prediction loop started")

    yield

    prediction_task.cancel()
    try:
        await prediction_task
    except asyncio.CancelledError:
        pass
    await ws_manager.stop()
    logger.info("API server stopped")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Quant Trading System API",
        description="REST API for monitoring and controlling the quantitative crypto trading system",
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    jwt_auth = setup_middleware(app)
    setup_error_handlers(app)

    app.include_router(auth.router, prefix="/api/v1/auth", tags=["Authentication"])
    app.include_router(portfolio.router, prefix="/api/v1/portfolio", tags=["Portfolio"])
    app.include_router(positions.router, prefix="/api/v1/positions", tags=["Positions"])
    app.include_router(risk.router, prefix="/api/v1/risk", tags=["Risk Management"])
    app.include_router(control.router, prefix="/api/v1/control", tags=["System Control"])
    app.include_router(alerts.router, prefix="/api/v1/alerts", tags=["Alerts"])
    app.include_router(health.router, prefix="/api/v1/health", tags=["Health"])
    app.include_router(copilot.router, prefix="/api/v1/copilot", tags=["AI Copilot"])
    app.include_router(whale.router, prefix="/api/v1/whale", tags=["Whale Tracking"])
    app.include_router(news.router, prefix="/api/v1/news", tags=["News Intelligence"])
    app.include_router(health_score.router, prefix="/api/v1/health", tags=["Portfolio Health"])
    app.include_router(journal.router, prefix="/api/v1/journal", tags=["Trade Journal"])
    app.include_router(calendar.router, prefix="/api/v1/calendar", tags=["Economic Calendar"])
    app.include_router(public.router, prefix="/api/v1/public", tags=["Public API"])
    app.include_router(webhooks.router, prefix="/api/v1/webhooks", tags=["Webhooks"])
    app.include_router(billing.router, prefix="/api/v1/billing", tags=["Billing"])
    app.include_router(reports.router, prefix="/api/v1/reports", tags=["Reports"])
    app.include_router(predictions.router, prefix="/api/v1/predictions", tags=["Predictions"])
    app.include_router(execution.router, prefix="/api/v1/engine", tags=["Engine & Execution"])
    app.include_router(strategies.router, prefix="/api/v1/strategies", tags=["Strategy Center"])
    app.include_router(sentiment.router, prefix="/api/v1/sentiment", tags=["Sentiment Analysis"])
    app.include_router(marketplace.router, prefix="/api/v1", tags=["Marketplace"])
    app.include_router(copy_trading.router, prefix="/api/v1", tags=["Copy Trading"])
    app.include_router(team_collaboration.router, prefix="/api/v1", tags=["Team Collaboration"])
    app.include_router(xai.router, prefix="/api/v1", tags=["Explainable AI"])
    app.include_router(market_scanner.router, prefix="/api/v1", tags=["Market Scanner"])
    app.include_router(tenant_provisioning.router, prefix="/api/v1", tags=["Tenant Provisioning"])
    app.include_router(revenue.router, prefix="/api/v1", tags=["Revenue Sharing"])
    app.include_router(onchain.router, prefix="/api/v1", tags=["On-Chain Analytics"])
    app.include_router(watchlist.router, prefix="/api/v1/watchlist", tags=["Watchlists"])
    app.include_router(markets.router, prefix="/api/v1", tags=["Live Markets"])
    app.include_router(orders.router, prefix="/api/v1/orders", tags=["Orders"])
    app.include_router(backtest.router, prefix="/api/v1/backtest", tags=["Backtesting"])
    app.include_router(community.router, prefix="/api/v1", tags=["Community"])
    app.include_router(paper_trading.router, prefix="/api/v1/paper-trading", tags=["Paper Trading"])
    app.include_router(notifications.router, prefix="/api/v1", tags=["Notifications"])

    # WebSocket endpoint for real-time data streaming
    @app.websocket("/ws/{client_id}")
    async def websocket_endpoint(websocket: WebSocket, client_id: str, token: Optional[str] = Query(None)):
        if not token:
            await websocket.close(code=4001, reason="Authentication required")
            return

        try:
            jwt_auth = app.state.jwt_auth
            payload = jwt_auth.verify_token(token)
            if payload is None:
                await websocket.close(code=4001, reason="Invalid token")
                return
        except Exception:
            await websocket.close(code=4001, reason="Invalid token")
            return

        await handle_websocket(websocket, ws_manager, client_id)

    # Serve static files (web UI)
    static_dir = os.path.join(os.path.dirname(__file__), "static")
    if os.path.isdir(static_dir):
        from fastapi.responses import Response

        class NoCacheStaticFiles(StaticFiles):
            async def get_response(self, path: str, scope):
                response = await super().get_response(path, scope)
                response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
                response.headers["Pragma"] = "no-cache"
                response.headers["Expires"] = "0"
                return response

        app.mount("/static", NoCacheStaticFiles(directory=static_dir), name="static")

        @app.get("/")
        async def serve_index():
            return FileResponse(os.path.join(static_dir, "index.html"))

        @app.get("/admin")
        async def serve_admin():
            admin_path = os.path.join(static_dir, "admin.html")
            if os.path.isfile(admin_path):
                resp = FileResponse(admin_path)
                resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
                resp.headers["Pragma"] = "no-cache"
                resp.headers["Expires"] = "0"
                return resp
            resp = FileResponse(os.path.join(static_dir, "index.html"))
            resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
            resp.headers["Pragma"] = "no-cache"
            resp.headers["Expires"] = "0"
            return resp

    from api.services.auth_service import set_jwt_auth
    set_jwt_auth(jwt_auth)

    app.state.ws_manager = ws_manager
    app.state.jwt_auth = jwt_auth

    app.state.openai_api_key = api_config.openai_api_key
    app.state.openai_model = api_config.openai_model
    if api_config.openai_api_key:
        logger.info(
            "OpenAI configured: model=%s, key=%s...%s",
            api_config.openai_model,
            api_config.openai_api_key[:8],
            api_config.openai_api_key[-4:],
        )
    else:
        logger.info(
            "OpenAI not configured — copilot will use template-based responses. "
            "Set OPENAI_API_KEY environment variable to enable AI-powered responses."
        )

    return app


# Create the application instance
app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.server:app",
        host=api_config.host,
        port=api_config.port,
        reload=api_config.debug,
        log_level="info",
    )
