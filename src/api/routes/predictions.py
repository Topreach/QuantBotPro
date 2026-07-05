"""
Predictions Routes
==================
REST API endpoints for strategy predictions, signals, and accuracy metrics.
Provides real-time prediction data for the Live Chart dashboard.

Phase 1 Enhancement:
- Ensemble prediction endpoint with probabilistic forecasts
- Calibrated probability and uncertainty estimates
- Continuous learning metrics and model leaderboard
- Feature importance tracking
"""

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Request

logger = logging.getLogger(__name__)
router = APIRouter()


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Safely convert any value to float, returning default on failure."""
    if value is None:
        return default
    try:
        return float(value)
    except (ValueError, TypeError, OverflowError):
        return default


def _safe_round(value: Any, decimals: int = 4) -> float:
    """Safely round a value to the given number of decimal places."""
    f = _safe_float(value)
    return round(f, decimals)


def _get_engine_components(request: Request) -> Dict[str, Any]:
    """Extract engine components from app state."""
    app = request.app
    return {
        "strategy_selector": getattr(app.state, "strategy_selector", None),
        "drift_engine": getattr(app.state, "drift_engine", None),
        "position_manager": getattr(app.state, "position_manager", None),
        "allocator": getattr(app.state, "allocator", None),
        "meta_drift_monitor": getattr(app.state, "meta_drift_monitor", None),
        "rotation_engine": getattr(app.state, "rotation_engine", None),
        "ensemble_engine": getattr(app.state, "ensemble_engine", None),
        "probability_calibrator": getattr(app.state, "probability_calibrator", None),
        "continuous_learner": getattr(app.state, "continuous_learner", None),
        "sentiment_collector": getattr(app.state, "sentiment_collector", None),
    }


@router.get("")
async def get_predictions(request: Request):
    """
    Get current strategy predictions, signals, and accuracy metrics.
    
    Returns:
        - strategies: List of active strategies with their signals and confidence
        - signals: Current buy/sell/hold signals per symbol
        - ensemble: Ensemble prediction with probabilistic forecast
        - calibration: Probability calibration status
        - accuracy: Prediction accuracy metrics
        - drift: Drift analysis for each strategy
        - meta_drift: Meta-drift monitoring status
        - allocation: Current allocation weights
        - continuous_learning: Model performance and leaderboard
    """
    components = _get_engine_components(request)
    strategy_selector = components["strategy_selector"]
    drift_engine = components["drift_engine"]
    position_manager = components["position_manager"]
    allocator = components["allocator"]
    meta_drift_monitor = components["meta_drift_monitor"]
    rotation_engine = components["rotation_engine"]
    ensemble_engine = components["ensemble_engine"]
    probability_calibrator = components["probability_calibrator"]
    continuous_learner = components["continuous_learner"]
    sentiment_collector = components["sentiment_collector"]

    # --- Collect sentiment data for AI predictions ---
    sentiment_data = {}
    sentiment_analysis = {}
    if sentiment_collector:
        try:
            from api.services.sentiment_service import SentimentService
            svc = SentimentService(sentiment_collector)
            sentiment_data = svc.get_sentiment_for_predictions()

            # Also run OpenAI-powered sentiment analysis if API key is available
            openai_key = getattr(request.app.state, "openai_api_key", "")
            openai_model = getattr(request.app.state, "openai_model", "gpt-4o-mini")
            if openai_key:
                try:
                    from openai import OpenAI
                    openai_client = OpenAI(api_key=openai_key)
                    sentiment_analysis = await svc.get_openai_sentiment_analysis(openai_client, openai_model)
                    logger.info("OpenAI sentiment analysis included in predictions")
                except Exception as oa_e:
                    logger.warning(f"OpenAI sentiment analysis failed in predictions: {oa_e}")
        except Exception as e:
            logger.warning(f"Failed to collect sentiment data for predictions: {e}")

    # Build strategies list with signals
    strategies = []
    signals = {}
    
    if strategy_selector:
        try:
            # Get allocation summary which includes signals and weights
            alloc_summary = strategy_selector.get_allocation_summary()
            
            # Build per-strategy signal info
            for name, signal_dict in alloc_summary.get("signals", {}).items():
                signal_info = {
                    "name": name,
                    "direction": signal_dict.get("direction", 0),
                    "confidence": signal_dict.get("confidence", 0.0),
                    "strength": signal_dict.get("strength", 0.0),
                    "weight": alloc_summary.get("weights", {}).get(name, 0.0),
                }
                strategies.append(signal_info)
                
                # Map to symbol-level signals if available
                symbol = signal_dict.get("symbol", "BTCUSDT")
                if symbol not in signals:
                    signals[symbol] = {
                        "symbol": symbol,
                        "action": "HOLD",
                        "confidence": 0.0,
                        "strength": 0.0,
                        "strategies": [],
                    }
                
                direction = signal_dict.get("direction", 0)
                action = "BUY" if direction > 0 else ("SELL" if direction < 0 else "HOLD")
                sig_confidence = signal_dict.get("confidence", 0.0)
                
                signals[symbol]["strategies"].append({
                    "name": name,
                    "action": action,
                    "confidence": sig_confidence,
                })
                
                # Aggregate signal: strongest confidence wins
                if sig_confidence > signals[symbol]["confidence"]:
                    signals[symbol]["action"] = action
                    signals[symbol]["confidence"] = sig_confidence
                    signals[symbol]["strength"] = signal_dict.get("strength", 0.0)
        except Exception as e:
            logger.warning(f"Failed to get strategy signals: {e}")

    # --- Phase 1: Ensemble Prediction ---
    ensemble_data = {}
    if ensemble_engine:
        try:
            # Get the latest ensemble prediction from app state
            app = request.app
            latest_pred = getattr(app.state, "latest_ensemble_prediction", None)
            if latest_pred is not None:
                # Handle both EnsemblePrediction objects and dicts (defensive)
                if hasattr(latest_pred, 'to_dict'):
                    ensemble_data = latest_pred.to_dict()
                elif isinstance(latest_pred, dict):
                    ensemble_data = latest_pred.copy()
                else:
                    ensemble_data = {"error": f"Unexpected prediction type: {type(latest_pred).__name__}"}
                
                # Add model weights and registered models
                registered = ensemble_engine.get_registered_models()
                ensemble_data["model_weights"] = {
                    name: mw.to_dict() for name, mw in registered.items()
                }
                
                # Add accuracy metrics
                accuracy_metrics = ensemble_engine.get_accuracy()
                ensemble_data["ensemble_accuracy"] = accuracy_metrics
                
                # Add prediction history summary (only if we have a symbol)
                pred_symbol = latest_pred.symbol if hasattr(latest_pred, 'symbol') else None
                if pred_symbol:
                    history = ensemble_engine.get_prediction_history(
                        pred_symbol, limit=5
                    )
                    ensemble_data["recent_predictions"] = [
                        p.to_dict() if hasattr(p, 'to_dict') else p
                        for p in history
                    ]
            else:
                # Return engine status even without a prediction yet
                ensemble_data["status"] = ensemble_engine.get_status()
        except Exception as e:
            logger.warning(f"Failed to get ensemble prediction: {e}")
            ensemble_data = {"error": str(e)}

    # --- Phase 1: Calibration Status ---
    calibration_data = {}
    if probability_calibrator:
        try:
            cal_status = probability_calibrator.get_status()
            calibration_data = {
                "n_samples": cal_status.get("n_samples", 0),
                "min_samples": cal_status.get("min_samples", 50),
                "calibration_method": cal_status.get("calibration_method", "none"),
                "average_brier_score": cal_status.get("average_brier_score", 0.0),
                "ece": cal_status.get("ece", 0.0),
                "ready": cal_status.get("n_samples", 0) >= cal_status.get("min_samples", 50),
            }
        except Exception as e:
            logger.warning(f"Failed to get calibration data: {e}")

    # --- Phase 1: Continuous Learning Status ---
    learning_data = {}
    if continuous_learner:
        try:
            learner_status = continuous_learner.get_status()
            learning_data = {
                "total_trades": learner_status.get("total_trades", 0),
                "n_models": learner_status.get("n_models", 0),
                "drift_alerts": learner_status.get("drift_alerts", 0),
                "retrain_triggers": learner_status.get("retrain_triggers", 0),
            }
            
            # Get leaderboard
            try:
                leaderboard = continuous_learner.get_leaderboard(top_n=5)
                learning_data["leaderboard"] = [
                    {
                        "rank": i + 1,
                        "model_name": entry.get("model_name", ""),
                        "composite_score": round(entry.get("composite_score", 0), 4),
                        "accuracy": round(entry.get("accuracy", 0), 4),
                        "sharpe_ratio": round(entry.get("sharpe_ratio", 0), 4),
                        "win_rate": round(entry.get("win_rate", 0), 4),
                        "n_trades": entry.get("n_trades", 0),
                    }
                    for i, entry in enumerate(leaderboard)
                ]
            except Exception:
                pass
            
            # Get feature importance
            try:
                feature_imp = continuous_learner.get_feature_importance(top_n=10)
                learning_data["feature_importance"] = feature_imp
            except Exception:
                pass
        except Exception as e:
            logger.warning(f"Failed to get learning data: {e}")

    # Get drift analysis
    drift_data = {}
    if drift_engine:
        try:
            drift_summary = drift_engine.get_summary()
            drift_data = {
                "n_strategies": drift_summary.get("n_strategies", 0),
                "total_observations": drift_summary.get("total_observations", 0),
                "strategies_with_significant_drift": drift_summary.get("strategies_with_significant_drift", 0),
                "rankings": [
                    {
                        "strategy": s,
                        "score": _safe_round(v, 4) if v is not None else 0.0,
                    }
                    for s, v in drift_summary.get("rankings", [])
                ],
            }
            
            # Get per-strategy drift details
            all_drifts = drift_engine.get_all_drifts()
            drift_data["details"] = {}
            for strat_name, strat_drift in all_drifts.items():
                drift_data["details"][strat_name] = {
                    "expected_return": _safe_round(strat_drift.get('expected', 0), 4),
                    "drift": _safe_round(strat_drift.get('drift', 0), 4),
                    "z_score": _safe_round(strat_drift.get('z_score', 0), 4),
                    "action": strat_drift.get("action", "monitor"),
                    "n_observations": strat_drift.get("n_observations", 0),
                }
        except Exception as e:
            logger.warning(f"Failed to get drift data: {e}")

    # Get meta-drift monitoring status
    meta_drift_status = {}
    if meta_drift_monitor:
        try:
            meta_drift_status = {
                "confidence": meta_drift_monitor.get_confidence(),
                "should_fallback": meta_drift_monitor.should_fallback(),
                "status": meta_drift_monitor.get_status(),
            }
        except Exception as e:
            logger.warning(f"Failed to get meta-drift status: {e}")

    # Get allocation data
    allocation = {}
    if allocator:
        try:
            alloc_report = allocator.get_allocation_report()
            allocation = {
                "capital": float(alloc_report.get("capital", 0)),
                "exposure": float(alloc_report.get("exposure", 0)),
                "exposure_ratio": float(alloc_report.get("exposure_ratio", 0)),
            }
        except Exception as e:
            logger.warning(f"Failed to get allocation data: {e}")

    # Get rotation engine status
    rotation_status = {}
    if rotation_engine:
        try:
            rotation_status = rotation_engine.get_status()
        except Exception as e:
            logger.warning(f"Failed to get rotation status: {e}")

    # Get open positions for context
    open_positions = []
    if position_manager:
        try:
            for pos in position_manager.get_open_positions():
                p = pos.to_dict()
                open_positions.append({
                    "strategy": p.get("strategy", ""),
                    "symbol": p.get("symbol", ""),
                    "direction": p.get("direction", 0),
                    "quantity": float(p.get("quantity", 0)),
                    "entry_price": float(p.get("entry_price", 0)),
                    "current_price": float(p.get("current_price", 0)),
                    "unrealized_pnl": float(p.get("unrealized_pnl", 0)),
                    "return_pct": float(p.get("return_pct", 0)),
                })
        except Exception as e:
            logger.warning(f"Failed to get positions: {e}")

    return {
        "strategies": strategies,
        "signals": list(signals.values()),
        "ensemble": ensemble_data,
        "calibration": calibration_data,
        "continuous_learning": learning_data,
        "drift": drift_data,
        "meta_drift": meta_drift_status,
        "allocation": allocation,
        "rotation": rotation_status,
        "open_positions": open_positions,
        "sentiment": sentiment_data,
        "sentiment_analysis": sentiment_analysis,
        "n_active_strategies": len(strategies),
        "n_signals": len(signals),
    }


@router.get("/accuracy")
async def get_prediction_accuracy(request: Request):
    """
    Get prediction accuracy metrics.
    
    Returns historical accuracy of strategy predictions based on
    drift engine data and position performance.
    
    Returns:
        - models: Array of model objects with accuracy, drift, calibration data
        - feature_importance: Dict of feature importance data
        - overall: Overall accuracy percentage
        - total_predictions: Total number of predictions tracked
        - correct_predictions: Number of correct predictions
        - meta_confidence: Meta-drift confidence score
        - meta_fallback: Whether meta-drift fallback is active
        - win_rate: Overall win rate from position manager
        - total_trades: Total closed trades
    """
    components = _get_engine_components(request)
    drift_engine = components["drift_engine"]
    position_manager = components["position_manager"]
    meta_drift_monitor = components["meta_drift_monitor"]
    ensemble_engine = components["ensemble_engine"]
    continuous_learner = components["continuous_learner"]
    probability_calibrator = components["probability_calibrator"]

    # Build models array in the format the frontend expects
    models = []
    overall_accuracy = 0.0
    total_predictions = 0
    correct_predictions = 0

    # Get drift data for all strategies
    drift_data = {}
    if drift_engine:
        try:
            all_drifts = drift_engine.get_all_drifts()
            for strat_name, strat_drift in all_drifts.items():
                z_score = _safe_float(strat_drift.get("z_score", 0))
                drift_data[strat_name] = {
                    "drift_score": abs(z_score) / 10.0 if z_score != 0 else 0.0,  # Normalize z-score to 0-1 scale
                    "drift_type": "concept",
                    "drift_severity": "high" if abs(z_score) > 3.0 else ("medium" if abs(z_score) > 2.0 else "low"),
                    "drift_action": strat_drift.get("action", "monitor"),
                    "drift_detected_at": None,
                    "expected_return": _safe_round(strat_drift.get('expected', 0), 4),
                    "z_score": _safe_round(z_score, 4),
                    "n_observations": strat_drift.get("n_observations", 0),
                }
        except Exception as e:
            logger.warning(f"Failed to get drift data for accuracy: {e}")

    # Get ensemble model details
    ensemble_models = {}
    if ensemble_engine:
        try:
            acc_metrics = ensemble_engine.get_accuracy()
            ensemble_models = acc_metrics.get("model_details", {})
        except Exception as e:
            logger.warning(f"Failed to get ensemble model details: {e}")

    # Get continuous learner data (leaderboard, feature importance, drift status)
    learner_leaderboard = []
    learner_feature_importance = {}
    learner_drift_status = {}
    if continuous_learner:
        try:
            learner_status = continuous_learner.get_status()
            learner_leaderboard = learner_status.get("leaderboard", [])
            learner_drift_status = learner_status.get("drift_status", {})
            
            # Get feature importance
            fi_data = continuous_learner.get_feature_importance(top_n=20)
            top_features = fi_data.get("top_features", [])
            learner_feature_importance = {
                feat["name"]: {
                    "importance": feat["importance"],
                    "stability": 0.85,  # Default stability
                    "last_updated": None,
                }
                for feat in top_features
            }
        except Exception as e:
            logger.warning(f"Failed to get learner data: {e}")

    # Get calibration data
    calibration_data = {}
    if probability_calibrator:
        try:
            cal_status = probability_calibrator.get_status()
            calibration_data = {
                "calibration_error": cal_status.get("ece", 0.0),
                "average_brier_score": cal_status.get("average_brier_score", 0.0),
                "n_samples": cal_status.get("n_samples", 0),
                "calibration_method": cal_status.get("calibration_method", "none"),
            }
        except Exception as e:
            logger.warning(f"Failed to get calibration data: {e}")

    # Get position performance stats
    win_rate = 0.0
    total_trades = 0
    winning_trades = 0
    if position_manager:
        try:
            closed = position_manager.get_closed_positions(limit=100)
            winning_trades = sum(1 for p in closed if _safe_float(p.to_dict().get("pnl", 0)) > 0)
            total_trades = len(closed)
            if total_trades > 0:
                win_rate = _safe_round((winning_trades / total_trades) * 100, 1)
        except Exception as e:
            logger.warning(f"Failed to get position stats: {e}")

    # Build per-strategy accuracy from drift engine history
    by_strategy_acc = {}
    if drift_engine:
        try:
            all_drifts = drift_engine.get_all_drifts()
            total = 0
            correct = 0
            
            for strat_name, strat_drift in all_drifts.items():
                strat_correct = 0
                strat_total = 0
                strat_tp = 0   # True positives: predicted up, actual up
                strat_fp = 0   # False positives: predicted up, actual down
                strat_tn = 0   # True negatives: predicted down, actual down
                strat_fn = 0   # False negatives: predicted down, actual up
                try:
                    history_df = drift_engine.get_drift_history(strat_name)
                    if history_df is not None and not history_df.empty:
                        for _, row in history_df.iterrows():
                            exp_val = row.get("expected", 0)
                            real_val = row.get("realized", 0)
                            if exp_val != 0 and real_val != 0:
                                strat_total += 1
                                if exp_val > 0 and real_val > 0:
                                    strat_correct += 1
                                    strat_tp += 1
                                elif exp_val < 0 and real_val < 0:
                                    strat_correct += 1
                                    strat_tn += 1
                                elif exp_val > 0 and real_val < 0:
                                    strat_fp += 1
                                elif exp_val < 0 and real_val > 0:
                                    strat_fn += 1
                except Exception:
                    pass
                
                total += strat_total
                correct += strat_correct
                
                strat_acc = _safe_round((strat_correct / strat_total) * 100, 1) if strat_total > 0 else 0.0
                strat_precision = _safe_round(strat_tp / (strat_tp + strat_fp), 4) if (strat_tp + strat_fp) > 0 else 0.0
                strat_recall = _safe_round(strat_tp / (strat_tp + strat_fn), 4) if (strat_tp + strat_fn) > 0 else 0.0
                strat_f1 = _safe_round(2 * strat_precision * strat_recall / (strat_precision + strat_recall), 4) if (strat_precision + strat_recall) > 0 else 0.0
                
                by_strategy_acc[strat_name] = {
                    "accuracy": strat_acc,
                    "predictions": strat_total,
                    "correct": strat_correct,
                    "tp": strat_tp,
                    "fp": strat_fp,
                    "tn": strat_tn,
                    "fn": strat_fn,
                    "precision": strat_precision,
                    "recall": strat_recall,
                    "f1_score": strat_f1,
                }
            
            total_predictions = total
            correct_predictions = correct
            if total > 0:
                overall_accuracy = _safe_round((correct / total) * 100, 1)
        except Exception as e:
            logger.warning(f"Failed to calculate accuracy: {e}")

    # Build the models array by merging data from all sources
    all_strategy_names = set()
    all_strategy_names.update(by_strategy_acc.keys())
    all_strategy_names.update(drift_data.keys())
    all_strategy_names.update(ensemble_models.keys())
    all_strategy_names.update(learner_drift_status.keys())

    # Collect model names from learner leaderboard
    leaderboard_names = set()
    for entry in learner_leaderboard:
        if isinstance(entry, dict):
            name = entry.get("model_name", "")
            if name:
                leaderboard_names.add(name)

    all_strategy_names.update(leaderboard_names)

    for strat_name in sorted(all_strategy_names):
        # Get accuracy from by_strategy
        acc_info = by_strategy_acc.get(strat_name, {})
        strat_accuracy = acc_info.get("accuracy", 0.0)
        strat_predictions = acc_info.get("predictions", 0)
        strat_precision = acc_info.get("precision", 0.0)
        strat_recall = acc_info.get("recall", 0.0)
        strat_f1 = acc_info.get("f1_score", 0.0)
        
        # Get drift info
        drift_info = drift_data.get(strat_name, {})
        drift_score = drift_info.get("drift_score", 0.0)
        drift_type = drift_info.get("drift_type", "concept")
        drift_severity = drift_info.get("drift_severity", "low")
        drift_action = drift_info.get("drift_action", "monitor")
        drift_detected_at = drift_info.get("drift_detected_at")
        
        # Get ensemble model info
        ensemble_info = ensemble_models.get(strat_name, {})
        if isinstance(ensemble_info, dict):
            ensemble_accuracy = ensemble_info.get("accuracy", 0)
            ensemble_sharpe = ensemble_info.get("sharpe_ratio", 0)
            ensemble_weight = ensemble_info.get("weight", 0)
        else:
            ensemble_accuracy = 0
            ensemble_sharpe = 0
            ensemble_weight = 0
        
        # Get learner info
        learner_perf = learner_drift_status.get(strat_name, {})
        needs_retrain = learner_perf.get("needs_retrain", False) if isinstance(learner_perf, dict) else False
        
        # Find matching leaderboard entry
        lb_entry = None
        for entry in learner_leaderboard:
            if isinstance(entry, dict) and entry.get("model_name", "") == strat_name:
                lb_entry = entry
                break
        
        lb_accuracy = (lb_entry.get("accuracy", 0) * 100) if lb_entry and isinstance(lb_entry, dict) else strat_accuracy
        lb_win_rate = (lb_entry.get("win_rate", 0) * 100) if lb_entry and isinstance(lb_entry, dict) else 0.0
        lb_n_trades = lb_entry.get("n_trades", strat_predictions) if lb_entry and isinstance(lb_entry, dict) else strat_predictions
        lb_sharpe = lb_entry.get("sharpe_ratio", ensemble_sharpe) if lb_entry and isinstance(lb_entry, dict) else ensemble_sharpe
        
        # Calibration error
        cal_error = calibration_data.get("calibration_error", 0.0)
        
        # Status: active if we have data, inactive otherwise
        has_data = strat_predictions > 0 or drift_score > 0 or ensemble_accuracy > 0
        status = "active" if has_data else "inactive"
        
        model_entry = {
            "name": strat_name,
            "model": strat_name,
            "accuracy": max(strat_accuracy, lb_accuracy) / 100.0 if max(strat_accuracy, lb_accuracy) > 1 else max(strat_accuracy, lb_accuracy),
            "precision": strat_precision,
            "recall": strat_recall,
            "f1_score": strat_f1,
            "total_trades": max(strat_predictions, lb_n_trades),
            "trades": max(strat_predictions, lb_n_trades),
            "win_rate": lb_win_rate / 100.0 if lb_win_rate > 1 else lb_win_rate,
            "sharpe_ratio": lb_sharpe,
            "drift_score": drift_score,
            "drift_type": drift_type,
            "drift_severity": drift_severity,
            "drift_action": drift_action,
            "drift_detected_at": drift_detected_at,
            "calibration_error": cal_error,
            "status": status,
            "retrain_needed": needs_retrain,
            "weight": ensemble_weight,
        }
        models.append(model_entry)

    # Get meta-drift confidence
    meta_confidence = None
    meta_fallback = False
    if meta_drift_monitor:
        try:
            conf = meta_drift_monitor.get_confidence()
            meta_confidence = _safe_round(conf * 100, 1) if conf is not None else None
            meta_fallback = meta_drift_monitor.should_fallback()
        except Exception as e:
            logger.warning(f"Failed to get meta-drift confidence: {e}")

    return {
        "models": models,
        "feature_importance": learner_feature_importance,
        "overall": overall_accuracy,
        "by_strategy": by_strategy_acc,
        "total_predictions": total_predictions,
        "correct_predictions": correct_predictions,
        "meta_confidence": meta_confidence,
        "meta_fallback": meta_fallback,
        "win_rate": win_rate,
        "total_trades": total_trades,
        "winning_trades": winning_trades,
    }


@router.get("/insights")
async def get_prediction_insights(request: Request):
    """
    Get AI-generated trading insights for the overview dashboard.

    Returns a list of insight objects with title, description, sentiment direction,
    and timestamp. Falls back to generating insights from current predictions
    if no dedicated insights engine is available.
    """
    components = _get_engine_components(request)
    drift_engine = components["drift_engine"]
    position_manager = components["position_manager"]
    meta_drift_monitor = components["meta_drift_monitor"]
    ensemble_engine = components["ensemble_engine"]
    continuous_learner = components["continuous_learner"]
    probability_calibrator = components["probability_calibrator"]
    sentiment_collector = components["sentiment_collector"]

    insights = []

    # Try to get insights from continuous learner
    if continuous_learner:
        try:
            learner_insights = continuous_learner.get_insights()
            if learner_insights and isinstance(learner_insights, list):
                for ins in learner_insights:
                    insights.append({
                        "title": ins.get("title", "AI Insight"),
                        "description": ins.get("description", ""),
                        "direction": ins.get("direction", "neutral"),
                        "confidence": ins.get("confidence", 0.0),
                        "timestamp": ins.get("timestamp", None),
                    })
        except Exception as e:
            logger.warning(f"Failed to get learner insights: {e}")

    # Fallback: generate insights from current predictions
    if not insights:
        try:
            # Get drift data for generating insights
            drift_summary = {}
            if drift_engine:
                drift_summary = drift_engine.get_summary()

            n_strategies = drift_summary.get("n_strategies", 0)
            n_drifted = drift_summary.get("strategies_with_significant_drift", 0)

            if n_strategies > 0:
                if n_drifted > 0:
                    insights.append({
                        "title": f"Drift detected in {n_drifted} strategy(ies)",
                        "description": f"Significant drift detected in {n_drifted} out of {n_strategies} active strategies. Consider reviewing strategy allocations.",
                        "direction": "warning",
                        "confidence": 0.75,
                        "timestamp": None,
                    })
                else:
                    insights.append({
                        "title": "All strategies stable",
                        "description": f"All {n_strategies} active strategies show no significant drift. Current allocation is optimal.",
                        "direction": "positive",
                        "confidence": 0.85,
                        "timestamp": None,
                    })

            # Add meta-drift insight
            if meta_drift_monitor:
                try:
                    confidence = meta_drift_monitor.get_confidence()
                    fallback = meta_drift_monitor.should_fallback()
                    if fallback:
                        insights.append({
                            "title": "Meta-drift fallback active",
                            "description": "System has switched to fallback mode due to high uncertainty. Trading may be restricted.",
                            "direction": "warning",
                            "confidence": 0.9,
                            "timestamp": None,
                        })
                    elif confidence is not None:
                        insights.append({
                            "title": f"Meta-drift confidence: {confidence:.1%}",
                            "description": "Meta-drift monitor indicates normal market conditions. No fallback required.",
                            "direction": "positive",
                            "confidence": confidence,
                            "timestamp": None,
                        })
                except Exception:
                    pass

            # Add ensemble insight
            if ensemble_engine:
                try:
                    acc = ensemble_engine.get_accuracy()
                    overall_acc = acc.get("overall_accuracy", 0)
                    if overall_acc:
                        insights.append({
                            "title": f"Ensemble accuracy: {overall_acc:.1%}",
                            "description": f"Ensemble model is performing with {overall_acc:.1%} accuracy across all predictions.",
                            "direction": "positive" if overall_acc > 0.5 else "negative",
                            "confidence": overall_acc,
                            "timestamp": None,
                        })
                except Exception:
                    pass

            # Add calibration insight
            if probability_calibrator:
                try:
                    cal_status = probability_calibrator.get_status()
                    ece = cal_status.get("ece", 0)
                    n_samples = cal_status.get("n_samples", 0)
                    if n_samples > 0:
                        insights.append({
                            "title": f"Calibration ECE: {ece:.2%}",
                            "description": f"Probability calibration error is {ece:.2%} based on {n_samples} samples. {'Well calibrated' if ece < 0.1 else 'Needs more data'}.",
                            "direction": "positive" if ece < 0.1 else "info",
                            "confidence": max(0, 1 - ece),
                            "timestamp": None,
                        })
                except Exception:
                    pass

        except Exception as e:
            logger.warning(f"Failed to generate fallback insights: {e}")

    # If still no insights, provide a default
    if not insights:
        insights.append({
            "title": "System initializing",
            "description": "The prediction engine is still collecting data. Insights will appear once sufficient data is available.",
            "direction": "info",
            "confidence": 0.5,
            "timestamp": None,
        })

    return {"insights": insights}
