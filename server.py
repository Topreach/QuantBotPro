"""
FastAPI Server
=============
Main application factory and entry point for the REST API.
"""

import asyncio
import logging
import os
import sys
import time
import warnings
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Dict, List, Optional

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

# Suppress benign NumPy RuntimeWarnings from rolling window operations
# on data with insufficient history (e.g., "Mean of empty slice",
# "invalid value encountered in scalar divide").
warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning, module="numpy")
warnings.filterwarnings("ignore", message="invalid value encountered in scalar divide", category=RuntimeWarning, module="numpy")

# Ensure src/ is on the Python path so that 'api' and other packages resolve
_src_dir = os.path.join(os.path.dirname(__file__), "src")
if os.path.isdir(_src_dir) and _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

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
    paper_trading,
    orders,
)
from api.websocket.manager import WebSocketManager, handle_websocket
from utils.config_loader import ConfigLoader

# Phase 1: Ensemble prediction, calibration, and continuous learning
from prediction import EnsembleEngine, ProbabilityCalibrator, ContinuousLearner

logger = logging.getLogger(__name__)

# Global WebSocket manager
ws_manager = WebSocketManager()


def _register_strategies(strategy_selector, config: Optional[Dict[str, Any]] = None) -> None:
    """Register all trading strategies with the strategy selector."""
    from strategies.momentum import MomentumStrategy
    from strategies.mean_reversion import MeanReversionStrategy
    from strategies.liquidation import LiquidationStrategy
    from strategies.basis_carry import BasisCarryStrategy
    from strategies.gamma_scalping import GammaScalpingStrategy
    from strategies.cash import CashStrategy
    from strategies.grid import GridStrategy
    from strategies.arbitrage import ArbitrageStrategy
    from strategies.scalping import ScalpingStrategy
    from strategies.swing import SwingStrategy
    from strategies.openai_strategy import OpenAIStrategy

    strategy_configs = config.get("strategies", {}) if config else {}

    strategy_classes = {
        "momentum": MomentumStrategy,
        "mean_reversion": MeanReversionStrategy,
        "liquidation": LiquidationStrategy,
        "basis_carry": BasisCarryStrategy,
        "gamma_scalping": GammaScalpingStrategy,
        "cash": CashStrategy,
        "grid": GridStrategy,
        "arbitrage": ArbitrageStrategy,
        "scalping": ScalpingStrategy,
        "swing": SwingStrategy,
        "openai": OpenAIStrategy,
    }

    strategies = []
    for name, cls in strategy_classes.items():
        cfg = strategy_configs.get(name, {})
        if cfg.get("enabled", True):
            strategies.append(cls(cfg))
        else:
            logger.info(f"Strategy '{name}' is disabled in config, skipping registration")

    strategy_selector.register_strategies(strategies)


async def _fetch_ohlcv_ccxt(
    symbol: str,
    timeframe: str = "1h",
    limit: int = 100,
    exchange_ids: Optional[List[str]] = None,
) -> Optional[pd.DataFrame]:
    """
    Fetch OHLCV data using CCXT with automatic exchange fallback.

    Tries each exchange in order until one succeeds. Supports any CCXT-compatible
    exchange including Bybit, OKX, Kraken, KuCoin, Gate.io, etc.

    Args:
        symbol: Trading pair (e.g., "BTC/USDT")
        timeframe: CCXT timeframe string (e.g., "1h", "15m", "1d")
        limit: Number of candles to fetch
        exchange_ids: Ordered list of exchange IDs to try (default: bybit, okx, kraken)

    Returns:
        DataFrame with columns [open, high, low, close, volume] indexed by timestamp,
        or None if all exchanges fail.
    """
    import ccxt.async_support as ccxt_async

    if exchange_ids is None:
        exchange_ids = ["bybit", "okx", "kraken"]

    # Normalize symbol to CCXT format (BTCUSDT -> BTC/USDT)
    ccxt_symbol = symbol
    if "/" not in symbol:
        # Try to infer the pair format
        if symbol.upper().endswith("USDT"):
            base = symbol[:-4]
            ccxt_symbol = f"{base}/USDT"
        elif symbol.upper().endswith("USD"):
            base = symbol[:-3]
            ccxt_symbol = f"{base}/USD"
        else:
            ccxt_symbol = symbol

    last_error = None
    for exchange_id in exchange_ids:
        exchange = None
        try:
            exchange_class = getattr(ccxt_async, exchange_id, None)
            if exchange_class is None:
                logger.debug(f"CCXT exchange '{exchange_id}' not available, skipping")
                continue

            exchange = exchange_class({
                "enableRateLimit": True,
                "rateLimit": 2000,
                "options": {
                    "defaultType": "spot",
                    "adjustForTimeDifference": True,
                },
            })

            # Fetch OHLCV data
            ohlcv = await exchange.fetch_ohlcv(ccxt_symbol, timeframe, limit=limit)
            if not ohlcv or len(ohlcv) < 20:
                logger.warning(
                    f"CCXT {exchange_id} returned only {len(ohlcv) if ohlcv else 0} candles "
                    f"for {ccxt_symbol}, trying next exchange"
                )
                continue

            # Parse into DataFrame
            records = []
            for k in ohlcv:
                records.append({
                    "timestamp": pd.Timestamp(k[0], unit="ms"),
                    "open": float(k[1]),
                    "high": float(k[2]),
                    "low": float(k[3]),
                    "close": float(k[4]),
                    "volume": float(k[5]),
                })

            df = pd.DataFrame(records)
            df.set_index("timestamp", inplace=True)
            df.sort_index(inplace=True)

            logger.info(
                f"Fetched {len(df)} candles for {ccxt_symbol} via CCXT {exchange_id} "
                f"(price={df.iloc[-1]['close']:.2f})"
            )
            return df

        except Exception as e:
            last_error = e
            logger.warning(
                f"CCXT {exchange_id} failed for {ccxt_symbol}: {e}"
            )
        finally:
            if exchange is not None:
                try:
                    await exchange.close()
                except Exception:
                    pass

    logger.error(
        f"All CCXT exchanges failed for {ccxt_symbol}: {last_error}"
    )
    return None


async def _run_prediction_tick(app: FastAPI) -> None:
    """Fetch market data and run all strategies to generate live predictions."""
    import aiohttp
    import socket
    from aiohttp.resolver import AsyncResolver

    symbols = ["BTCUSDT", "ETHUSDT", "BNBUSDT"]
    selector = app.state.strategy_selector
    drift_engine = app.state.drift_engine
    meta_drift = app.state.meta_drift_monitor
    rotation = app.state.rotation_engine
    ensemble = app.state.ensemble_engine
    calibrator = app.state.probability_calibrator
    learner = app.state.continuous_learner
    sentiment_service = getattr(app.state, "sentiment_service", None)
    meta_learner = getattr(app.state, "meta_learner", None)
    adaptive_controller = getattr(app.state, "adaptive_controller", None)

    # Exchange fallback configuration
    # Order: Binance REST (primary), then CCXT exchanges, then Freqtrade
    ccxt_fallback_exchanges = ["bybit", "okx", "kraken"]

    # Try to get Freqtrade connector from app state if available
    freqtrade_connector = getattr(app.state, "freqtrade_connector", None)

    # --- OpenAI Strategy Integration ---
    # Find the OpenAI strategy from the selector and configure it with the API key
    openai_strategy = None
    try:
        strat = selector.get_strategies().get("openai")
        if strat is not None:
            openai_strategy = strat
            api_key = getattr(app.state, "openai_api_key", "")
            api_model = getattr(app.state, "openai_model", "gpt-4o-mini")
            openai_strategy.configure_openai(api_key=api_key, model=api_model)
            logger.debug(
                "OpenAIStrategy configured for prediction tick (key=%s)",
                "set" if api_key else "not set",
            )
    except Exception as oa_cfg_err:
        logger.debug(f"OpenAIStrategy configuration skipped: {oa_cfg_err}")

    # Reuse one aiohttp session for all symbols in this tick
    # Use AsyncResolver with explicit DNS servers to work around Windows DNS resolution issues
    resolver = AsyncResolver(nameservers=["8.8.8.8", "1.1.1.1"])
    connector = aiohttp.TCPConnector(resolver=resolver, family=socket.AF_INET)
    async with aiohttp.ClientSession(connector=connector) as session:
        # Collect market data for all symbols first (needed for OpenAI context)
        market_data_map: Dict[str, pd.DataFrame] = {}
        features_map: Dict[str, pd.DataFrame] = {}

        for symbol in symbols:
            df = None
            current_price = None
            exchange_used = "binance"
            # --- Attempt 1: Binance REST API (primary) ---
            try:
                url = f"https://api.binance.com/api/v3/klines?symbol={symbol}&interval=1h&limit=100"
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        # Parse into DataFrame
                        records = []
                        for k in data:
                            records.append({
                                "timestamp": pd.Timestamp(k[0], unit="ms"),
                                "open": float(k[1]),
                                "high": float(k[2]),
                                "low": float(k[3]),
                                "close": float(k[4]),
                                "volume": float(k[5]),
                            })
                        df = pd.DataFrame(records)
                        df.set_index("timestamp", inplace=True)
                        df.sort_index(inplace=True)
                        logger.debug(f"Fetched {len(df)} candles for {symbol} from Binance REST")
                    else:
                        logger.warning(f"Binance API returned {resp.status} for {symbol}")
            except Exception as binance_err:
                logger.warning(f"Binance REST API failed for {symbol}: {binance_err}")

            # --- Attempt 2: CCXT exchange fallback ---
            if df is None or len(df) < 20:
                logger.info(f"Binance unavailable for {symbol}, trying CCXT fallback exchanges...")
                df = await _fetch_ohlcv_ccxt(
                    symbol=symbol,
                    timeframe="1h",
                    limit=100,
                    exchange_ids=ccxt_fallback_exchanges,
                )
                if df is not None and len(df) >= 20:
                    exchange_used = "ccxt"
                    logger.info(f"Using CCXT fallback for {symbol}")

            # --- Attempt 3: Freqtrade connector fallback ---
            if (df is None or len(df) < 20) and freqtrade_connector is not None:
                try:
                    logger.info(f"CCXT fallback unavailable for {symbol}, trying Freqtrade...")
                    # Freqtrade uses / in symbol format (e.g., BTC/USDT)
                    ft_symbol = symbol.replace("-", "/")
                    if "USDT" in ft_symbol and "/" not in ft_symbol:
                        base = ft_symbol.replace("USDT", "")
                        ft_symbol = f"{base}/USDT"
                    ft_data = await freqtrade_connector.fetch_ohlcv(
                        symbol=ft_symbol,
                        timeframe="1h",
                        limit=100,
                    )
                    if ft_data and len(ft_data) >= 20:
                        records = []
                        for candle in ft_data:
                            records.append({
                                "timestamp": pd.Timestamp(candle["timestamp"], unit="ms"),
                                "open": float(candle["open"]),
                                "high": float(candle["high"]),
                                "low": float(candle["low"]),
                                "close": float(candle["close"]),
                                "volume": float(candle["volume"]),
                            })
                        df = pd.DataFrame(records)
                        df.set_index("timestamp", inplace=True)
                        df.sort_index(inplace=True)
                        exchange_used = "freqtrade"
                        logger.info(f"Using Freqtrade fallback for {symbol}")
                except Exception as ft_err:
                    logger.warning(f"Freqtrade fallback failed for {symbol}: {ft_err}")

            # If all data sources failed, skip this symbol
            if df is None or len(df) < 20:
                logger.error(f"All data sources failed for {symbol}, skipping prediction tick")
                continue

            current_price = df.iloc[-1]["close"]

            # Compute comprehensive features for strategy signals
            df["return_1"] = df["close"].pct_change()
            df["return_5"] = df["close"].pct_change(5)
            df["return_10"] = df["close"].pct_change(10)
            df["return_20"] = df["close"].pct_change(20)
            df["sma_10"] = df["close"].rolling(10).mean()
            df["sma_20"] = df["close"].rolling(20).mean()
            df["sma_50"] = df["close"].rolling(50).mean()
            df["volatility"] = df["return_1"].rolling(20).std()
            df["volatility_20"] = df["volatility"]  # alias for strategies that look for volatility_20

            # RSI (14-period)
            delta = df["close"].diff()
            gain = delta.where(delta > 0, 0.0).rolling(14).mean()
            loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
            rs = gain / (loss + 1e-10)
            df["rsi_14"] = 100 - (100 / (1 + rs))

            # Volume ratio
            df["volume_ratio_20"] = df["volume"] / (df["volume"].rolling(20).mean() + 1e-10)

            # Volume change (5-period)
            df["volume_change_5"] = df["volume"].pct_change(5)

            # Price relative to SMA
            df["price_to_sma_20"] = df["close"] / df["sma_20"] - 1
            df["price_to_sma_50"] = df["close"] / df["sma_50"] - 1

            # Bollinger Bands (20-period, 2 std)
            bb_mid = df["close"].rolling(20).mean()
            bb_std = df["close"].rolling(20).std()
            bb_upper = bb_mid + 2 * bb_std
            bb_lower = bb_mid - 2 * bb_std
            df["bb_position_20"] = (df["close"] - bb_lower) / (bb_upper - bb_lower + 1e-10)

            # Price position within 20-period range
            roll_high = df["high"].rolling(20).max()
            roll_low = df["low"].rolling(20).min()
            df["price_position_20"] = (df["close"] - roll_low) / (roll_high - roll_low + 1e-10)

            # Stochastic oscillator (14-period)
            stoch_low = df["low"].rolling(14).min()
            stoch_high = df["high"].rolling(14).max()
            stoch_k_raw = (df["close"] - stoch_low) / (stoch_high - stoch_low + 1e-10) * 100
            df["stoch_k_14"] = stoch_k_raw
            df["stoch_d_14"] = stoch_k_raw.rolling(3).mean()

            # Volatility ratio (short-term vol / long-term vol)
            vol_short = df["return_1"].rolling(5).std()
            vol_long = df["return_1"].rolling(20).std()
            df["vol_ratio_20"] = vol_short / (vol_long + 1e-10)

            # ATR (14-period)
            tr = pd.concat([
                df["high"] - df["low"],
                abs(df["high"] - df["close"].shift(1)),
                abs(df["low"] - df["close"].shift(1)),
            ], axis=1).max(axis=1)
            df["atr_14"] = tr.rolling(14).mean()
            df["atr_percent"] = df["atr_14"] / df["close"] * 100

            features = df.copy()

            # Store data for OpenAI strategy context (used in batched API call)
            market_data_map[symbol] = df
            features_map[symbol] = features

            # --- Inject sentiment features into prediction pipeline ---
            if sentiment_service is not None:
                try:
                    sentiment_data = sentiment_service.get_sentiment_for_predictions()
                    if sentiment_data:
                        # Add sentiment features to the features DataFrame
                        features["sentiment_overall"] = sentiment_data.get("overall_sentiment", 0.0)
                        features["sentiment_fear_greed"] = sentiment_data.get("fear_greed_index", 50)
                        # Per-asset sentiment
                        asset_sentiment = sentiment_data.get("assets", {})
                        symbol_base = symbol.replace("USDT", "")
                        sym_sentiment = asset_sentiment.get(symbol_base, {})
                        features["sentiment_score"] = sym_sentiment.get("score", 0.0)
                        features["sentiment_volume_ratio"] = sym_sentiment.get("volume_ratio", 1.0)
                        # Update strategy selector with sentiment data
                        selector.update_sentiment(sentiment_data)
                except Exception as sent_err:
                    logger.debug(f"Sentiment injection skipped: {sent_err}")

            # Update drift engine with strategy-specific expected returns
            if len(df) > 1:
                actual_return = df.iloc[-1]["close"] / df.iloc[-2]["close"] - 1
                for s_name in selector.strategy_names:
                    # Get the signal's expected return if available
                    signal = selector.current_signals.get(s_name)
                    if signal is not None:
                        # Use direction * confidence as the expected return magnitude
                        exp_ret = signal.direction * signal.confidence * 0.01  # scale to ~1% max
                    else:
                        exp_ret = 0.0
                    drift_engine.update_expectations(
                        strategy=s_name,
                        expected_return=exp_ret,
                        realized_return=actual_return,
                    )

            # Run strategy selection
            selected = selector.select_strategies(
                market_data=df,
                features=features,
                regime_probs=None,
            )

            # --- Phase 1: Ensemble Prediction ---
            # Collect all current signals from the strategy selector
            ensemble_signals = dict(selector.current_signals)
            if ensemble_signals and ensemble:
                # Generate ensemble prediction
                ensemble_pred = ensemble.predict(
                    symbol=symbol,
                    signals=ensemble_signals,
                    market_data=df,
                    features=features,
                )

                # Store the latest ensemble prediction for API access
                app.state.latest_ensemble_prediction = ensemble_pred

                # --- Phase 2: Meta-Learner Stacking Ensemble ---
                # Use meta-learner to refine the ensemble prediction
                if meta_learner is not None:
                    try:
                        # Build strategy-level feature dicts for meta-learner
                        meta_directions = {}
                        meta_confidences = {}
                        meta_weights = {}
                        for s_name, sig in ensemble_signals.items():
                            meta_directions[s_name] = sig.direction
                            meta_confidences[s_name] = sig.confidence / 100.0  # normalize to 0-1
                            meta_weights[s_name] = selected.get(s_name, 0.0)

                        # Market features for context
                        meta_market_features = {
                            "volatility": float(df.iloc[-1].get("volatility", 0.02)),
                            "volume_ratio": float(df.iloc[-1].get("volume_ratio_20", 1.0)),
                            "rsi": float(df.iloc[-1].get("rsi_14", 50)),
                        }

                        # Get meta-learned prediction
                        meta_result = meta_learner.predict(
                            strategy_directions=meta_directions,
                            strategy_confidences=meta_confidences,
                            strategy_weights=meta_weights,
                            base_probability_up=ensemble_pred.probability_up,
                            market_features=meta_market_features,
                        )

                        # Store meta result in ensemble metadata
                        ensemble_pred.metadata["meta_probability_up"] = meta_result["meta_probability_up"]
                        ensemble_pred.metadata["meta_weight"] = meta_result["meta_weight"]
                        ensemble_pred.metadata["meta_confidence"] = meta_result["meta_confidence"]
                        ensemble_pred.metadata["meta_n_samples"] = meta_result["n_samples"]

                        # Override probability_up with meta-blended value if meta is confident
                        if meta_result["meta_weight"] > 0.1:
                            ensemble_pred.probability_up = meta_result["meta_probability_up"]
                            logger.info(
                                f"Meta-learner adjusted prob_up for {symbol}: "
                                f"{ensemble_pred.probability_up:.2%} "
                                f"(weight={meta_result['meta_weight']:.2f})"
                            )
                    except Exception as meta_err:
                        logger.debug(f"Meta-learner prediction skipped: {meta_err}")

                # Calibrate the probability if calibrator is available
                if calibrator:
                    calibrated = calibrator.calibrate(
                        ensemble_pred.probability_up,
                        method="auto",
                    )
                    # Store calibrated probability
                    ensemble_pred.metadata["calibrated_probability"] = calibrated.calibrated_probability
                    ensemble_pred.metadata["calibration_method"] = calibrated.calibration_method
                    ensemble_pred.metadata["aleatoric_uncertainty"] = calibrated.aleatoric_uncertainty
                    ensemble_pred.metadata["epistemic_uncertainty"] = calibrated.epistemic_uncertainty

                # Record outcome in calibrator if we have actual_return
                if len(df) > 1 and calibrator:
                    was_correct = (
                        (ensemble_pred.action == "BUY" and actual_return > 0) or
                        (ensemble_pred.action == "SELL" and actual_return < 0) or
                        (ensemble_pred.action == "HOLD" and abs(actual_return) < 0.001)
                    )
                    calibrator.record(ensemble_pred.probability_up, was_correct)

                # Record trade in continuous learner
                if learner and len(df) > 1:
                    for s_name in ensemble_signals:
                        sig = ensemble_signals[s_name]
                        learner.record_trade(s_name, {
                            "predicted_direction": sig.direction,
                            "confidence": sig.confidence,
                            "actual_return": actual_return,
                            "features_used": {
                                "rsi_14": float(df.iloc[-1].get("rsi_14", 50)),
                                "volume_ratio_20": float(df.iloc[-1].get("volume_ratio_20", 1.0)),
                                "volatility": float(df.iloc[-1].get("volatility", 0.02)),
                                "price_to_sma_20": float(df.iloc[-1].get("price_to_sma_20", 0)),
                                "price_to_sma_50": float(df.iloc[-1].get("price_to_sma_50", 0)),
                            },
                            "predicted_probability": ensemble_pred.probability_up,
                        })

                # Record outcome in meta-learner for training
                if meta_learner is not None and len(df) > 1:
                    try:
                        meta_directions = {}
                        meta_confidences = {}
                        meta_weights = {}
                        for s_name, sig in ensemble_signals.items():
                            meta_directions[s_name] = sig.direction
                            meta_confidences[s_name] = sig.confidence / 100.0
                            meta_weights[s_name] = selected.get(s_name, 0.0)

                        meta_market_features = {
                            "volatility": float(df.iloc[-1].get("volatility", 0.02)),
                            "volume_ratio": float(df.iloc[-1].get("volume_ratio_20", 1.0)),
                            "rsi": float(df.iloc[-1].get("rsi_14", 50)),
                        }

                        meta_learner.record_outcome(
                            strategy_directions=meta_directions,
                            strategy_confidences=meta_confidences,
                            strategy_weights=meta_weights,
                            actual_return=actual_return,
                            market_features=meta_market_features,
                        )

                        # Track meta-learner accuracy
                        meta_prob = ensemble_pred.metadata.get("meta_probability_up", ensemble_pred.probability_up)
                        meta_learner.record_actual_outcome(
                            blended_prob=meta_prob,
                            actual_return=actual_return,
                        )
                    except Exception as meta_rec_err:
                        logger.debug(f"Meta-learner outcome recording skipped: {meta_rec_err}")

                logger.info(
                    f"Ensemble prediction for {symbol}: action={ensemble_pred.action}, "
                    f"prob_up={ensemble_pred.probability_up:.2%}, "
                    f"confidence={ensemble_pred.confidence:.2%}, "
                    f"consensus={ensemble_pred.consensus_strength:.2%}, "
                    f"risk={ensemble_pred.risk}"
                )

                # --- Adaptive Learning Feedback Loop ---
                # Record strategy outcomes and update adaptive weights
                if len(df) > 1:
                    try:
                        for s_name in ensemble_signals:
                            sig = ensemble_signals[s_name]
                            strategy_correct = (
                                (sig.direction > 0 and actual_return > 0) or
                                (sig.direction < 0 and actual_return < 0) or
                                (abs(sig.direction) < 0.1 and abs(actual_return) < 0.001)
                            )
                            selector.record_strategy_outcome(
                                strategy_name=s_name,
                                return_pct=actual_return,
                                was_correct=strategy_correct,
                            )
                        # Update adaptive weights based on prediction accuracy
                        selector.update_weights_from_accuracy(
                            prediction_accuracy=ensemble_pred.confidence
                        )
                    except Exception as adapt_err:
                        logger.debug(f"Adaptive learning update skipped: {adapt_err}")

                # --- Phase 4: Adaptive Controller ---
                # Record outcomes and get parameter adjustments
                if adaptive_controller is not None and len(df) > 1:
                    try:
                        # Record prediction outcome
                        pred_was_correct = (
                            (ensemble_pred.action == "BUY" and actual_return > 0) or
                            (ensemble_pred.action == "SELL" and actual_return < 0) or
                            (ensemble_pred.action == "HOLD" and abs(actual_return) < 0.001)
                        )
                        current_vol = float(df.iloc[-1].get("volatility", 0.02))

                        # Get current drawdown from risk governor
                        current_dd = 0.0
                        rg = app.state.risk_governor
                        if hasattr(rg, "get_analytics"):
                            analytics = rg.get_analytics()
                            current_dd = analytics.get("max_drawdown", 0.0)

                        adaptive_controller.record_outcome(
                            accuracy=1.0 if pred_was_correct else 0.0,
                            sharpe_ratio=None,
                            volatility=current_vol,
                            drawdown=current_dd,
                        )

                        # Get regime from selector for adaptive tuning
                        regime = getattr(selector, "_current_regime", "neutral")

                        # Compute parameter adjustments
                        adjusted_params = adaptive_controller.get_adjustments(regime=regime)

                        # Apply adjustments to relevant components
                        # (components read from app.state or config as needed)
                        app.state._adaptive_params = adjusted_params

                        logger.debug(
                            "AdaptiveController: acc=%.2f, vol=%.4f, regime=%s, "
                            "aggr=%.2f, min_conf=%.1f",
                            pred_was_correct,
                            current_vol,
                            regime,
                            adjusted_params.get("aggressiveness", 0.5),
                            adjusted_params.get("min_confidence", 30.0),
                        )
                    except Exception as ac_err:
                        logger.debug(f"Adaptive controller update skipped: {ac_err}")

            # Update rotation engine
            for s_name, weight in selected.items():
                if isinstance(weight, (int, float)):
                    try:
                        rotation.update_strategy_performance(
                            strategy=s_name,
                            return_value=actual_return if len(df) > 1 else 0.0,
                            score=weight,
                        )
                    except Exception as rot_err:
                        logger.debug(f"Rotation update skipped for {s_name}: {rot_err}")

            # Record prediction in meta drift monitor
            for s_name, signal in selector.current_signals.items():
                try:
                    predicted_drift = signal.direction * signal.confidence * 0.01
                    expected_return = 0.0
                    if drift_engine is not None:
                        try:
                            exp_state = drift_engine.get_strategy_state(s_name)
                            if exp_state and "expected_return" in exp_state:
                                expected_return = exp_state["expected_return"]
                        except Exception:
                            pass
                    meta_drift.record_prediction(
                        predicted_drift=predicted_drift,
                        actual_return=actual_return if len(df) > 1 else 0.0,
                        expected_return=expected_return,
                        drift_z_score=0.0,
                    )
                except Exception as meta_err:
                    logger.debug(f"Meta drift record skipped for {s_name}: {meta_err}")

            logger.debug(f"Prediction tick for {symbol}: {len(selected)} strategies, price={current_price:.2f}")

            # Record risk analytics data
            try:
                rg = app.state.risk_governor
                if hasattr(rg, 'record_return') and len(df) > 1:
                    rg.record_return(actual_return)
                if hasattr(rg, 'record_equity_snapshot'):
                    rg.record_equity_snapshot(
                        equity=getattr(app.state, "current_equity", 10000.0),
                        exposure=getattr(app.state, "current_exposure", 0.0),
                        timestamp=time.time(),
                    )
            except Exception as risk_err:
                logger.debug(f"Risk analytics record skipped: {risk_err}")

            # Push real-time update via WebSocket after each symbol
            try:
                ws = app.state.ws_manager
                if ws.get_connected_count() > 0:
                    # Portfolio update with ensemble data
                    ensemble_data = {}
                    if ensemble:
                        ep = getattr(app.state, "latest_ensemble_prediction", None)
                        if ep:
                            ensemble_data = {
                                "action": ep.action,
                                "probability_up": ep.probability_up,
                                "confidence": ep.confidence,
                                "consensus_strength": ep.consensus_strength,
                                "risk": ep.risk,
                                "n_models": ep.n_models,
                            }
                    await ws.broadcast_portfolio_update({
                        "symbol": symbol,
                        "price": current_price,
                        "equity": getattr(app.state, "current_equity", 10000.0),
                        "exposure": getattr(app.state, "current_exposure", 0.0),
                        "strategies": list(selected.keys()),
                        "ensemble": ensemble_data,
                    })
                    # Position update
                    pm = app.state.position_manager
                    open_positions = pm.get_open_positions() if hasattr(pm, "get_open_positions") else []
                    await ws.broadcast_position_update({
                        "symbol": symbol,
                        "price": current_price,
                        "open_positions": len(open_positions) if isinstance(open_positions, list) else 0,
                    })
                    # Risk update (only after last symbol to avoid spam)
                    if symbol == symbols[-1]:
                        try:
                            rg = app.state.risk_governor
                            check_result = rg.check(
                                getattr(app.state, "current_equity", 10000.0),
                                getattr(app.state, "current_exposure", 0.0),
                            )
                            await ws.broadcast_risk_update({
                                "passed": check_result.get("passed", True),
                                "trading_halted": check_result.get("trading_halted", False),
                                "halt_reason": check_result.get("halt_reason"),
                                "n_critical": check_result.get("n_critical", 0),
                                "n_high": check_result.get("n_high", 0),
                            })
                        except Exception as risk_ws_err:
                            logger.debug(f"Risk WebSocket push skipped: {risk_ws_err}")
            except Exception as ws_err:
                logger.debug(f"WebSocket push skipped: {ws_err}")

        # --- Refresh OpenAI strategy signals for next tick ---
        # After all symbols are processed, trigger the batched OpenAI API call
        # so the cached response is ready for the next prediction tick.
        if openai_strategy is not None and market_data_map:
            try:
                # Collect sentiment data for OpenAI context
                oa_sentiment = None
                if sentiment_service is not None:
                    try:
                        oa_sentiment = sentiment_service.get_sentiment_for_predictions()
                    except Exception:
                        pass

                await openai_strategy.refresh_signals(
                    symbols=symbols,
                    market_data_map=market_data_map,
                    features_map=features_map,
                    sentiment_data=oa_sentiment,
                )
                logger.debug("OpenAIStrategy signals refreshed for next tick")
            except Exception as oa_refresh_err:
                logger.debug(f"OpenAIStrategy refresh skipped: {oa_refresh_err}")


async def _background_prediction_loop(app: FastAPI) -> None:
    """Background task that periodically runs strategies to generate predictions."""
    try:
        count = 0
        while True:
            await _run_prediction_tick(app)

            # Periodically collect on-chain data (every 10 ticks = 10 mins)
            if count % 10 == 0:
                collector = getattr(app.state, "onchain_collector", None)
                if collector:
                    try:
                        await collector.collect_all()
                        logger.info("Background on-chain data collection complete")
                    except Exception as e:
                        logger.error(f"On-chain collection error: {e}")

            count += 1
            await asyncio.sleep(60)  # Run every 60 seconds
    except asyncio.CancelledError:
        logger.info("Background prediction loop cancelled")


def _init_engine_components(app: FastAPI) -> Dict[str, Any]:
    """Initialize engine components and store them in app.state.

    This creates default/empty instances so the dashboard APIs return
    meaningful data rather than crashing with None references.
    """
    # Load system config
    loader = ConfigLoader()
    config = loader.load()

    # --- Position Manager ---
    from portfolio.position_manager import PositionManager
    position_manager = PositionManager()

    # --- Allocator ---
    from portfolio.allocator import UncertaintyAwareAllocator
    allocator = UncertaintyAwareAllocator(config=config.get("allocator", {}))

    # --- Risk Governor ---
    from portfolio.risk_governor import RiskGovernor
    risk_governor = RiskGovernor(config=config.get("risk_governor", {}))

    # --- Kill Switch ---
    from governance.kill_switch import KillSwitch
    kill_switch = KillSwitch(config=config.get("kill_switch", {}))

    # --- Strategy Selector ---
    from selection.strategy_selector import StrategySelector
    from expectation.drift_engine import DriftEngine
    from expectation.crowding_detector import CrowdingDetector
    drift_engine = DriftEngine(config=config.get("drift", {}))
    crowding_detector = CrowdingDetector(config=config.get("crowding", {}))
    strategy_selector = StrategySelector(
        drift_engine=drift_engine,
        crowding_detector=crowding_detector,
        config=config.get("selection", {}),
    )

    # Register all strategies for live predictions
    _register_strategies(strategy_selector, config=config)

    # --- Risk Engine ---
    from portfolio.risk_engine import RiskEngine
    risk_engine = RiskEngine(config=config.get("risk", {}))

    # --- Kelly Sizing ---
    from portfolio.optimization.kelly_sizing import KellySizing
    kelly_sizing = KellySizing(config=config.get("kelly", {}))

    # --- Alert Manager ---
    from monitoring.alert_manager import AlertManager
    alert_manager = AlertManager(config=config.get("alerts", {}))

    # --- On-chain Collector ---
    from alternative_data.onchain_metrics import OnChainMetricsCollector
    onchain_collector = OnChainMetricsCollector(config=config.get("onchain", {}))

    # --- Social Sentiment Collector ---
    from alternative_data.social_sentiment import SocialSentimentCollector
    sentiment_collector = SocialSentimentCollector(config=config.get("sentiment", {}))

    # --- Sentiment Service (for prediction integration) ---
    from api.services.sentiment_service import SentimentService
    sentiment_service = SentimentService(collector=sentiment_collector)

    # --- Metrics Collector ---
    from monitoring.metrics_collector import MetricsCollector
    metrics_collector = MetricsCollector(config=config.get("metrics", {}))

    # --- Audit Logger ---
    from security.audit_logger import AuditLogger
    audit_logger = AuditLogger(config=config.get("audit", {}))

    # --- Slippage Model ---
    from execution.slippage_model import SlippageModel
    slippage_model = SlippageModel(config=config.get("slippage", {}))

    # --- Meta Drift Monitor ---
    from governance.meta_drift import MetaDriftMonitor
    meta_drift_monitor = MetaDriftMonitor(config=config.get("meta_drift", {}))

    # --- Rotation Engine ---
    from selection.rotation_engine import RotationEngine
    rotation_engine = RotationEngine(config=config.get("rotation", {}))

    # --- Phase 1: Ensemble Prediction Engine ---
    ensemble_config = config.get("ensemble", {})
    ensemble_engine = EnsembleEngine(config=ensemble_config)

    # Register all strategies with the ensemble engine
    for s_name in strategy_selector.strategy_names:
        ensemble_engine.register_model(s_name, initial_weight=1.0)

    logger.info(
        f"EnsembleEngine initialized with {len(strategy_selector.strategy_names)} strategies"
    )

    # --- Phase 1: Probability Calibrator ---
    calibrator_config = config.get("calibration", {})
    probability_calibrator = ProbabilityCalibrator(config=calibrator_config)
    logger.info("ProbabilityCalibrator initialized")

    # --- Phase 1: Continuous Learner ---
    learner_config = config.get("continuous_learning", {})
    continuous_learner = ContinuousLearner(config=learner_config)
    logger.info("ContinuousLearner initialized")

    # --- Phase 2: Meta-Learner (Stacking Ensemble) ---
    from prediction.meta_learner import MetaLearner
    meta_learner = MetaLearner(config=config.get("meta_learner", {}))
    logger.info("MetaLearner initialized")

    # --- Phase 4: Adaptive AI Controller ---
    from governance.adaptive_controller import AdaptiveController
    adaptive_controller = AdaptiveController(config=config.get("adaptive_controller", {}))
    logger.info("AdaptiveController initialized")

    # --- Phase 2: Explanation Engine (XAI) ---
    from copilot.explanation_engine import ExplanationEngine
    explanation_engine = ExplanationEngine(config=config.get("explanation", {}))
    logger.info("ExplanationEngine initialized")

    # --- Phase 3: Copy Trading Engine ---
    from copilot.copy_trading_engine import CopyTradingEngine
    copy_trading_engine = CopyTradingEngine(config=config.get("copy_trading", {}))
    logger.info("CopyTradingEngine initialized")

    # --- Phase 3: Team Collaboration Engine ---
    from copilot.team_collaboration import TeamCollaborationEngine
    team_collaboration_engine = TeamCollaborationEngine(config=config.get("team_collaboration", {}))
    logger.info("TeamCollaborationEngine initialized")

    # --- Paper Trading Manager ---
    # Manages virtual $1,000 paper trading accounts for each user.
    # Allows users to test the system in live market conditions before
    # committing real capital.
    from portfolio.paper_trading import PaperTradingManager
    paper_config = portfolio_config.get("paper_trading", {})
    paper_trading_manager = PaperTradingManager(config=paper_config)
    logger.info(
        "PaperTradingManager initialized (default_capital=$%.2f, enabled=%s)",
        paper_config.get("default_capital", 1000.0),
        paper_config.get("enabled", True),
    )

    # --- Initial capital ---
    # Default capital for when no exchange is connected (paper trading / fallback).
    # When a user connects an exchange via API keys, the real exchange balance
    # is fetched at startup and used instead of this config value.
    portfolio_config = config.get("portfolio", {})
    initial_capital = portfolio_config.get("initial_capital", 10000.0)

    # Store everything in app.state
    app.state.position_manager = position_manager
    app.state.allocator = allocator
    app.state.risk_governor = risk_governor
    app.state.kill_switch = kill_switch
    app.state.drift_engine = drift_engine
    app.state.crowding_detector = crowding_detector
    app.state.strategy_selector = strategy_selector
    app.state.risk_engine = risk_engine
    app.state.kelly_sizing = kelly_sizing
    app.state.alert_manager = alert_manager
    app.state.onchain_collector = onchain_collector
    app.state.sentiment_collector = sentiment_collector
    app.state.sentiment_service = sentiment_service
    app.state.metrics_collector = metrics_collector
    app.state.audit_logger = audit_logger
    app.state.slippage_model = slippage_model
    app.state.meta_drift_monitor = meta_drift_monitor
    app.state.rotation_engine = rotation_engine
    app.state.ensemble_engine = ensemble_engine
    app.state.probability_calibrator = probability_calibrator
    app.state.continuous_learner = continuous_learner
    app.state.meta_learner = meta_learner
    app.state.adaptive_controller = adaptive_controller
    app.state.explanation_engine = explanation_engine
    app.state.copy_trading_engine = copy_trading_engine
    app.state.team_collaboration_engine = team_collaboration_engine
    app.state.paper_trading_manager = paper_trading_manager
    app.state.latest_ensemble_prediction = None
    app.state.initial_capital = initial_capital
    app.state.current_equity = initial_capital
    app.state.current_exposure = 0.0

    logger.info(f"Engine components initialized (initial_capital={initial_capital})")
    return {
        "position_manager": position_manager,
        "allocator": allocator,
        "risk_governor": risk_governor,
        "kill_switch": kill_switch,
    }


async def _fetch_exchange_balances(app: FastAPI) -> float:
    """Try to fetch real balances from all users' connected exchanges.

    This is the key integration: when users connect their exchange API keys,
    the system reads the actual account balance from the exchange in real-time.
    The total balance across all exchanges becomes the effective trading capital.

    Returns:
        The total USDT-equivalent balance across all connected exchanges,
        or 0.0 if no exchanges are connected or fetching fails.
    """
    from api.services.user_service import get_all_users
    from execution.exchange_client import ExchangeClient

    users = get_all_users()
    total_balance = 0.0
    exchange_count = 0

    for user in users:
        connections = user.get("exchange_connections", [])
        for conn in connections:
            if not conn.get("is_active", False):
                continue
            try:
                exchange_id = conn.get("exchange", "").lower()
                api_key = conn.get("api_key", "")
                api_secret = conn.get("api_secret", "")
                if not exchange_id or not api_key or not api_secret:
                    continue

                client = ExchangeClient(
                    exchange_id=exchange_id,
                    config={},
                    api_key=api_key,
                    api_secret=api_secret,
                )
                await client.connect()
                balance = await client.get_balance()
                await client.disconnect()

                # Sum up USDT and BTC-equivalent balances
                # CCXT returns balances keyed by currency
                usdt_balance = balance.get("USDT", {}).get("total", 0)
                btc_balance = balance.get("BTC", {}).get("total", 0)
                eth_balance = balance.get("ETH", {}).get("total", 0)

                # Rough USD conversion (will be refined with real prices)
                # For now, USDT is 1:1, BTC and ETH use approximate prices
                conn_total = usdt_balance
                if btc_balance > 0:
                    conn_total += btc_balance * 60000  # Approx BTC price
                if eth_balance > 0:
                    conn_total += eth_balance * 3000   # Approx ETH price

                if conn_total > 0:
                    total_balance += conn_total
                    exchange_count += 1
                    logger.info(
                        f"Fetched exchange balance: {conn['label']} ({exchange_id}) = "
                        f"${conn_total:,.2f} (USDT={usdt_balance}, BTC={btc_balance}, ETH={eth_balance})"
                    )

                    # Update the stored balance on the connection record
                    conn["balance"] = conn_total

            except Exception as e:
                logger.warning(
                    f"Failed to fetch balance for exchange connection "
                    f"'{conn.get('label', 'unknown')}': {e}"
                )

    if exchange_count > 0:
        logger.info(
            f"Total exchange balance across {exchange_count} connection(s): "
            f"${total_balance:,.2f}"
        )
    else:
        logger.info("No exchange balances fetched (no active exchange connections)")

    return total_balance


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

    # Seed demo user if no users exist (persistent across restarts)
    from api.services.user_service import seed_demo_user
    demo = seed_demo_user()
    if demo:
        logger.info(
            "Demo account ready — email: %s, password: %s",
            demo["email"],
            demo["password"],
        )

    # Try to fetch real exchange balances from connected exchanges.
    # If successful, override the config-based capital with the real balance.
    # This is how real trading platforms work — the exchange balance IS the capital.
    try:
        exchange_balance = await _fetch_exchange_balances(app)
        if exchange_balance > 0:
            app.state.initial_capital = exchange_balance
            app.state.current_equity = exchange_balance
            logger.info(
                f"Using real exchange balance as trading capital: "
                f"${exchange_balance:,.2f} "
                f"(config default was ${app.state.initial_capital:,.2f})"
            )
    except Exception as e:
        logger.warning(f"Exchange balance fetch failed, using config default: {e}")

    # Start background prediction loop
    prediction_task = asyncio.create_task(_background_prediction_loop(app))
    logger.info("Background prediction loop started")

    yield

    # Shutdown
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

    # Setup middleware
    jwt_auth = setup_middleware(app)
    setup_error_handlers(app)

    # Register routers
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
    app.include_router(paper_trading.router, prefix="/api/v1/paper-trading", tags=["Paper Trading"])
    app.include_router(orders.router, prefix="/api/v1/orders", tags=["Orders"])

    # WebSocket endpoint for real-time data streaming
    @app.websocket("/ws/{client_id}")
    async def websocket_endpoint(websocket: WebSocket, client_id: str, token: Optional[str] = Query(None)):
        """WebSocket endpoint for real-time data streaming."""
        # Validate token if provided
        if token:
            try:
                jwt_auth = app.state.jwt_auth
                payload = jwt_auth.verify_token(token)
                if payload is None:
                    logger.warning(f"WebSocket connection rejected: invalid token for client_id={client_id}")
                    await websocket.close(code=4001, reason="Invalid token")
                    return
            except Exception as e:
                logger.warning(f"WebSocket connection rejected: token validation error for client_id={client_id}: {e}")
                await websocket.close(code=4001, reason="Invalid token")
                return

        await handle_websocket(websocket, ws_manager, client_id)

    # Serve static files (web UI)
    static_dir = os.path.join(os.path.dirname(__file__), "src", "api", "static")
    if os.path.isdir(static_dir):
        from fastapi.responses import Response

        class NoCacheStaticFiles(StaticFiles):
            """StaticFiles that sets Cache-Control: no-cache on every response."""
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
            """Serve the admin dashboard (separate from user dashboard)."""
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

    # Initialize auth service with JWT auth instance
    from api.services.auth_service import set_jwt_auth
    set_jwt_auth(jwt_auth)

    # Store WebSocket manager in app state
    app.state.ws_manager = ws_manager
    app.state.jwt_auth = jwt_auth

    # Store OpenAI configuration in app state for copilot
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
    from dotenv import load_dotenv

    # Load .env file before anything else so API keys are available
    load_dotenv()

    uvicorn.run(
        "api.server:app",
        host=api_config.host,
        port=api_config.port,
        reload=api_config.debug,
        log_level="info",
    )
