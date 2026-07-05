"""
Prediction Loop
===============
Background prediction loop for the API server.
Extracted from api/server.py to reduce file size and improve organization.
"""

import asyncio
import logging
import time
from typing import Any, Dict, Optional

import aiohttp
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Exchange fallback configuration
CCXT_FALLBACK_EXCHANGES = ["bybit", "okx", "kraken"]


async def _fetch_ohlcv_ccxt(
    symbol: str,
    timeframe: str = "1h",
    limit: int = 100,
    exchange_ids: Optional[list] = None,
) -> Optional[list]:
    """
    Fetch OHLCV data using CCXT with automatic exchange fallback.
    Tries each exchange in order until one succeeds.
    Returns a list of candle dicts [{timestamp, open, high, low, close, volume}, ...].
    """
    import ccxt.async_support as ccxt_async

    if exchange_ids is None:
        exchange_ids = CCXT_FALLBACK_EXCHANGES

    ccxt_symbol = symbol
    if "/" not in symbol:
        if symbol.upper().endswith("USDT"):
            base = symbol[:-4]
            ccxt_symbol = f"{base}/USDT"
        elif symbol.upper().endswith("BUSD"):
            base = symbol[:-4]
            ccxt_symbol = f"{base}/BUSD"
        else:
            ccxt_symbol = symbol

    last_error = None
    for exchange_id in exchange_ids:
        exchange = None
        try:
            exchange_class = getattr(ccxt_async, exchange_id, None)
            if exchange_class is None:
                logger.warning(f"CCXT exchange '{exchange_id}' not found, skipping")
                continue

            exchange = exchange_class({
                "enableRateLimit": True,
                "options": {"defaultType": "spot"},
            })
            ohlcv = await exchange.fetch_ohlcv(ccxt_symbol, timeframe, limit=limit)
            if ohlcv and len(ohlcv) > 0:
                candles = []
                for k in ohlcv:
                    candles.append({
                        "timestamp": int(k[0]),
                        "open": float(k[1]),
                        "high": float(k[2]),
                        "low": float(k[3]),
                        "close": float(k[4]),
                        "volume": float(k[5]),
                    })
                logger.info(f"Fetched {len(candles)} candles for {symbol} via CCXT/{exchange_id}")
                return candles
        except Exception as e:
            last_error = e
            logger.debug(f"CCXT {exchange_id} failed for {symbol}: {e}")
        finally:
            if exchange is not None:
                try:
                    await exchange.close()
                except Exception:
                    pass

    if last_error:
        logger.warning(f"All CCXT exchanges failed for {symbol}: {last_error}")
    return None


async def _run_prediction_tick(app: Any) -> None:
    """Fetch market data and run all strategies to generate live predictions."""
    import aiohttp
    import socket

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

    # Try to get Freqtrade connector from app state if available
    freqtrade_connector = getattr(app.state, "freqtrade_connector", None)

    # --- OpenAI Strategy Integration ---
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

    async with aiohttp.ClientSession() as session:
        for symbol in symbols:
            df = None
            current_price = None
            exchange_used = "binance"
            try:
                # --- Attempt 1: Binance REST API (primary) ---
                url = f"https://api.binance.com/api/v3/klines?symbol={symbol}&interval=1h&limit=100"
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    if resp.status == 200:
                        data_binance = await resp.json()
                    else:
                        logger.warning(f"Binance API returned {resp.status} for {symbol}")
                        data_binance = None
                if data_binance is not None:
                    records = []
                    for k in data_binance:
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
            except Exception as binance_err:
                logger.warning(f"Binance REST API failed for {symbol}: {binance_err}")

            # --- Attempt 2: CCXT exchange fallback ---
            if df is None or len(df) < 20:
                logger.info(f"Binance unavailable for {symbol}, trying CCXT fallback exchanges...")
                candle_data = await _fetch_ohlcv_ccxt(
                    symbol=symbol,
                    timeframe="1h",
                    limit=100,
                    exchange_ids=CCXT_FALLBACK_EXCHANGES,
                )
                if candle_data is not None and len(candle_data) >= 20:
                    records = []
                    for candle in candle_data:
                        records.append({
                            "timestamp": pd.Timestamp(candle["timestamp"], unit="ms"),
                            "open": candle["open"],
                            "high": candle["high"],
                            "low": candle["low"],
                            "close": candle["close"],
                            "volume": candle["volume"],
                        })
                    df = pd.DataFrame(records)
                    df.set_index("timestamp", inplace=True)
                    df.sort_index(inplace=True)
                    exchange_used = "ccxt"
                    logger.info(f"Using CCXT fallback for {symbol}")

            # --- Attempt 3: Freqtrade connector fallback ---
            if (df is None or len(df) < 20) and freqtrade_connector is not None:
                try:
                    logger.info(f"CCXT fallback unavailable for {symbol}, trying Freqtrade...")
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

            if df is None or len(df) < 20:
                logger.error(f"All data sources failed for {symbol}, skipping prediction tick")
                continue

            current_price = df.iloc[-1]["close"]

            # Compute features
            df["return_1"] = df["close"].pct_change()
            df["return_5"] = df["close"].pct_change(5)
            df["return_10"] = df["close"].pct_change(10)
            df["return_20"] = df["close"].pct_change(20)
            df["sma_10"] = df["close"].rolling(10).mean()
            df["sma_20"] = df["close"].rolling(20).mean()
            df["sma_50"] = df["close"].rolling(50).mean()
            df["volatility"] = df["return_1"].rolling(20).std()
            df["volatility_20"] = df["volatility"]

            delta = df["close"].diff()
            gain = delta.where(delta > 0, 0.0).rolling(14).mean()
            loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
            rs = gain / (loss + 1e-10)
            df["rsi_14"] = 100 - (100 / (1 + rs))

            df["volume_ratio_20"] = df["volume"] / (df["volume"].rolling(20).mean() + 1e-10)
            df["volume_change_5"] = df["volume"].pct_change(5)
            df["price_to_sma_20"] = df["close"] / df["sma_20"] - 1
            df["price_to_sma_50"] = df["close"] / df["sma_50"] - 1

            bb_mid = df["close"].rolling(20).mean()
            bb_std = df["close"].rolling(20).std()
            bb_upper = bb_mid + 2 * bb_std
            bb_lower = bb_mid - 2 * bb_std
            df["bb_position_20"] = (df["close"] - bb_lower) / (bb_upper - bb_lower + 1e-10)

            roll_high = df["high"].rolling(20).max()
            roll_low = df["low"].rolling(20).min()
            df["price_position_20"] = (df["close"] - roll_low) / (roll_high - roll_low + 1e-10)

            stoch_low = df["low"].rolling(14).min()
            stoch_high = df["high"].rolling(14).max()
            stoch_k_raw = (df["close"] - stoch_low) / (stoch_high - stoch_low + 1e-10) * 100
            df["stoch_k_14"] = stoch_k_raw
            df["stoch_d_14"] = stoch_k_raw.rolling(3).mean()

            vol_short = df["return_1"].rolling(5).std()
            vol_long = df["return_1"].rolling(20).std()
            df["vol_ratio_20"] = vol_short / (vol_long + 1e-10)

            tr = pd.concat([
                df["high"] - df["low"],
                abs(df["high"] - df["close"].shift(1)),
                abs(df["low"] - df["close"].shift(1)),
            ], axis=1).max(axis=1)
            df["atr_14"] = tr.rolling(14).mean()
            df["atr_percent"] = df["atr_14"] / df["close"] * 100

            features = df.copy()

            # --- Inject sentiment features into prediction pipeline ---
            if sentiment_service is not None:
                try:
                    sentiment_data = sentiment_service.get_sentiment_for_predictions()
                    if sentiment_data:
                        features["sentiment_overall"] = sentiment_data.get("overall_sentiment", 0.0)
                        features["sentiment_fear_greed"] = sentiment_data.get("fear_greed_index", 50)
                        asset_sentiment = sentiment_data.get("assets", {})
                        symbol_base = symbol.replace("USDT", "")
                        sym_sentiment = asset_sentiment.get(symbol_base, {})
                        features["sentiment_score"] = sym_sentiment.get("score", 0.0)
                        features["sentiment_volume_ratio"] = sym_sentiment.get("volume_ratio", 1.0)
                        selector.update_sentiment(sentiment_data)
                except Exception as sent_err:
                    logger.debug(f"Sentiment injection skipped: {sent_err}")

            # Update drift engine with strategy-specific expected returns
            if len(df) > 1:
                actual_return = df.iloc[-1]["close"] / df.iloc[-2]["close"] - 1
                for s_name in selector.strategy_names:
                    signal = selector.current_signals.get(s_name)
                    if signal is not None:
                        exp_ret = signal.direction * signal.confidence * 0.01
                    else:
                        exp_ret = 0.0
                    drift_engine.update_expectations(
                        strategy=s_name,
                        expected_return=exp_ret,
                        realized_return=actual_return,
                    )

            # Ensure symbol is available in market_data for strategy signal tagging
            df["symbol"] = symbol

            # Run strategy selection
            selected = selector.select_strategies(
                market_data=df,
                features=features,
                regime_probs=None,
            )

            # --- Phase 1: Ensemble Prediction ---
            ensemble_signals = dict(selector.current_signals)
            if ensemble_signals and ensemble:
                ensemble_pred = ensemble.predict(
                    symbol=symbol,
                    signals=ensemble_signals,
                    market_data=df,
                    features=features,
                )

                app.state.latest_ensemble_prediction = ensemble_pred

                # --- Phase 2: Meta-Learner Stacking Ensemble ---
                if meta_learner is not None:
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

                        meta_result = meta_learner.predict(
                            strategy_directions=meta_directions,
                            strategy_confidences=meta_confidences,
                            strategy_weights=meta_weights,
                            base_probability_up=ensemble_pred.probability_up,
                            market_features=meta_market_features,
                        )

                        ensemble_pred.metadata["meta_probability_up"] = meta_result["meta_probability_up"]
                        ensemble_pred.metadata["meta_weight"] = meta_result["meta_weight"]
                        ensemble_pred.metadata["meta_confidence"] = meta_result["meta_confidence"]
                        ensemble_pred.metadata["meta_n_samples"] = meta_result["n_samples"]

                        if meta_result["meta_weight"] > 0.1:
                            ensemble_pred.probability_up = meta_result["meta_probability_up"]
                            logger.info(
                                f"Meta-learner adjusted prob_up for {symbol}: "
                                f"{ensemble_pred.probability_up:.2%} "
                                f"(weight={meta_result['meta_weight']:.2f})"
                            )
                    except Exception as meta_err:
                        logger.debug(f"Meta-learner prediction skipped: {meta_err}")

                # Calibrate the probability
                if calibrator:
                    calibrated = calibrator.calibrate(
                        ensemble_pred.probability_up,
                        method="auto",
                    )
                    ensemble_pred.metadata["calibrated_probability"] = calibrated.calibrated_probability
                    ensemble_pred.metadata["calibration_method"] = calibrated.calibration_method
                    ensemble_pred.metadata["aleatoric_uncertainty"] = calibrated.aleatoric_uncertainty
                    ensemble_pred.metadata["epistemic_uncertainty"] = calibrated.epistemic_uncertainty

                if len(df) > 1 and calibrator:
                    was_correct = (
                        (ensemble_pred.action == "BUY" and actual_return > 0) or
                        (ensemble_pred.action == "SELL" and actual_return < 0) or
                        (ensemble_pred.action == "HOLD" and abs(actual_return) < 0.001)
                    )
                    calibrator.record(ensemble_pred.probability_up, was_correct)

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
                        selector.update_weights_from_accuracy(
                            prediction_accuracy=ensemble_pred.confidence
                        )
                    except Exception as adapt_err:
                        logger.debug(f"Adaptive learning update skipped: {adapt_err}")

                # --- Adaptive Controller ---
                if adaptive_controller is not None and len(df) > 1:
                    try:
                        pred_was_correct = (
                            (ensemble_pred.action == "BUY" and actual_return > 0) or
                            (ensemble_pred.action == "SELL" and actual_return < 0) or
                            (ensemble_pred.action == "HOLD" and abs(actual_return) < 0.001)
                        )
                        current_vol = float(df.iloc[-1].get("volatility", 0.02))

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

                        regime = getattr(selector, "_current_regime", "neutral")
                        adjusted_params = adaptive_controller.get_adjustments(regime=regime)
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

            for s_name, signal in selector.current_signals.items():
                try:
                    meta_drift.record_prediction(
                        strategy=s_name,
                        predicted_direction=signal.direction,
                        confidence=signal.confidence,
                        actual_return=actual_return if len(df) > 1 else 0.0,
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
                    await ws.broadcast_portfolio_update({
                        "symbol": symbol,
                        "price": current_price,
                        "equity": getattr(app.state, "current_equity", 10000.0),
                        "exposure": getattr(app.state, "current_exposure", 0.0),
                        "strategies": list(selected.keys()),
                    })
                    pm = app.state.position_manager
                    open_positions = pm.get_open_positions() if hasattr(pm, "get_open_positions") else []
                    await ws.broadcast_position_update({
                        "symbol": symbol,
                        "price": current_price,
                        "open_positions": len(open_positions) if isinstance(open_positions, list) else 0,
                    })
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

            except Exception as e:
                logger.error(f"Error in prediction tick for {symbol}: {e}")


async def _background_prediction_loop(app: Any) -> None:
    """Background task that periodically runs strategies to generate predictions."""
    try:
        count = 0
        while True:
            await _run_prediction_tick(app)

            if count % 10 == 0:
                collector = getattr(app.state, "onchain_collector", None)
                if collector:
                    try:
                        await collector.collect_all()
                        logger.info("Background on-chain data collection complete")
                    except Exception as e:
                        logger.error(f"On-chain collection error: {e}")

            count += 1
            await asyncio.sleep(60)
    except asyncio.CancelledError:
        logger.info("Background prediction loop cancelled")
