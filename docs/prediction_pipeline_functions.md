# Prediction Pipeline: Complete Function Inventory

> **Purpose**: Comprehensive listing of every function that contributes to generating predictions in the AI Prediction Center. Each entry includes file location, line number, what it does, and how it contributes to prediction accuracy.

---

## 1. ORCHESTRATOR LAYER — The Main Prediction Loop

### [`_background_prediction_loop()`](path:quant-system/src/api/server.py&line=348)
- **Line**: 348
- **Type**: `async def`
- **What it does**: Infinite background loop that runs every 60 seconds. Calls `_run_prediction_tick()` and every 10th iteration triggers on-chain data collection.
- **Contribution to accuracy**: **Critical** — This is the heartbeat of the entire prediction system. Without it, no predictions are generated.

### [`_run_prediction_tick()`](path:quant-system/src/api/server.py&line=91)
- **Line**: 91
- **Type**: `async def`
- **What it does**: The central orchestrator of a single prediction cycle. Coordinates all components:
  1. Fetches Binance klines for BTCUSDT, ETHUSDT, BNBUSDT
  2. Computes features (returns, SMAs, RSI, volume ratio, price-to-SMA)
  3. Updates drift engine with expected vs realized returns
  4. Calls `strategy_selector.select_strategies()` to get strategy weights
  5. Calls `ensemble_engine.predict()` to generate ensemble prediction
  6. Calls `probability_calibrator.calibrate()` to calibrate probabilities
  7. Records trades in `continuous_learner.record_trade()`
  8. Updates rotation engine with strategy performance
  9. Records predictions in meta drift monitor
  10. Records returns and equity snapshots in risk governor
  11. Pushes real-time updates via WebSocket
- **Contribution to accuracy**: **Critical** — This function orchestrates ALL prediction components. Every accuracy-improving mechanism flows through here.

### [`_init_engine_components()`](path:quant-system/src/api/server.py&line=371)
- **Line**: 371
- **Type**: `def`
- **What it does**: Initializes all engine components at startup: PositionManager, StrategySelector, DriftEngine, EnsembleEngine, ProbabilityCalibrator, ContinuousLearner, RotationEngine, MetaDriftMonitor, RiskGovernor, WebSocketManager, SentimentService, OnchainCollector.
- **Contribution to accuracy**: **Critical** — Without proper initialization, no component can function.

---

## 2. DATA INGESTION LAYER — Raw Market Data

### Binance API Data Fetching (inside `_run_prediction_tick`)
- **Lines**: 110-134
- **What it does**: Fetches 100 hourly klines (OHLCV) from `https://api.binance.com/api/v3/klines` for BTCUSDT, ETHUSDT, BNBUSDT.
- **Contribution to accuracy**: **Critical** — All predictions are based on this data. If data is stale or incorrect, all downstream predictions are wrong.

### Feature Computation (inside `_run_prediction_tick`)
- **Lines**: 140-163
- **Features computed**:
  - `return_1`, `return_5`, `return_20` — Returns over 1, 5, 20 periods
  - `sma_10`, `sma_20`, `sma_50` — Simple moving averages
  - `rsi_14` — Relative Strength Index (14-period)
  - `volume_ratio_20` — Volume relative to 20-period average
  - `price_to_sma_10`, `price_to_sma_20`, `price_to_sma_50` — Price relative to SMAs
- **Contribution to accuracy**: **Critical** — These features are the inputs to ALL 6 strategies. Poor feature engineering = poor predictions.

---

## 3. STRATEGY LAYER — Signal Generation (6 Strategies)

### 3.1 [`MomentumStrategy.generate_signal()`](path:quant-system/src/strategies/momentum.py&line=32)
- **Line**: 32
- **Type**: Method
- **What it does**: Trend-following strategy. Computes multi-timeframe momentum (5, 20, 50 periods), MA crossover, RSI confirmation, and volume confirmation. Uses Z-score entry/exit thresholds (1.5/0.5).
- **Signal logic**: Long when Z > 1.5 AND RSI > 50 AND volume_ratio > 0.8. Short when Z < -1.5 AND RSI < 50 AND volume_ratio > 0.8.
- **Contribution to accuracy**: **High** — Captures trending markets. Most active in trending regimes.

### 3.2 [`MeanReversionStrategy.generate_signal()`](path:quant-system/src/strategies/mean_reversion.py&line=27)
- **Line**: 27
- **Type**: Method
- **What it does**: Mean reversion strategy. Uses Bollinger Band position, RSI, stochastic oscillator, and price position within range. Entry at Z < -2.0 (oversold) or Z > 2.0 (overbought).
- **Signal logic**: Long when oversold (BB < 0.2, RSI < 30). Short when overbought (BB > 0.8, RSI > 70).
- **Contribution to accuracy**: **High** — Captures mean reversion in ranging markets. Complements momentum.

### 3.3 [`LiquidationStrategy.generate_signal()`](path:quant-system/src/strategies/liquidation.py&line=32)
- **Line**: 32
- **Type**: Method
- **What it does**: Liquidation harvesting. Detects rapid price moves (>5%) with volume spikes (>2x) and volatility expansion (>1.5x). Enters after cascade exhaustion (volatility contraction).
- **Signal logic**: Long after sharp drop + exhaustion. Short after sharp rally + exhaustion.
- **Contribution to accuracy**: **Medium** — Only active during liquidation events. Captures rebound profits but rarely triggers.

### 3.4 [`BasisCarryStrategy.generate_signal()`](path:quant-system/src/strategies/basis_carry.py&line=32)
- **Line**: 32
- **Type**: Method
- **What it does**: Funding rate arbitrage. Uses funding rate (or futures-spot basis as proxy). Goes long when funding is negative (shorts pay longs), short when funding is positive.
- **Signal logic**: Long when funding_rate < -0.0001. Short when funding_rate > 0.0001.
- **Contribution to accuracy**: **Medium** — Captures carry but requires funding rate data which may not always be available.

### 3.5 [`GammaScalpingStrategy.generate_signal()`](path:quant-system/src/strategies/gamma_scalping.py&line=35)
- **Line**: 35
- **Type**: Method
- **What it does**: Volatility harvesting. Computes volatility percentile and vol-of-vol. Goes long vol when percentile < 30% (expect expansion), short vol when percentile > 70% (expect contraction).
- **Signal logic**: Long vol when vol_percentile < 0.3 AND vol_ratio < 0.8. Short vol when vol_percentile > 0.7 AND vol_ratio > 1.2.
- **Contribution to accuracy**: **Medium** — Captures volatility regime changes. Fallback mode when no options data.

### 3.6 [`CashStrategy.generate_signal()`](path:quant-system/src/strategies/cash.py&line=35)
- **Line**: 35
- **Type**: Method
- **What it does**: Capital preservation. Always returns neutral (direction=0, confidence=1.0). Monitors volatility percentile but never generates a trading signal.
- **Signal logic**: Always neutral. Acts as default allocation when all other strategies have negative drift.
- **Contribution to accuracy**: **Critical for risk management** — Prevents over-trading and reduces drawdowns. The most important strategy for capital preservation.

### 3.7 [`BaseStrategy.update_position()`](path:quant-system/src/strategies/base_strategy.py&line=134)
- **Line**: 134
- **Type**: Method
- **What it does**: Tracks position changes, calculates trade returns, records trade history.
- **Contribution to accuracy**: **Medium** — Enables performance tracking which feeds into strategy selection.

### 3.8 [`BaseStrategy.get_performance()`](path:quant-system/src/strategies/base_strategy.py&line=155)
- **Line**: 155
- **Type**: Method
- **What it does**: Calculates Sharpe ratio, Sortino ratio, win rate, profit factor, max drawdown, Calmar ratio, average holding period.
- **Contribution to accuracy**: **High** — Performance metrics feed into strategy selection and rotation.

---

## 4. STRATEGY SELECTION LAYER

### 4.1 [`StrategySelector.select_strategies()`](path:quant-system/src/selection/strategy_selector.py&line=83)
- **Line**: 83
- **Type**: Method
- **What it does**: The core allocation engine. For each strategy:
  1. Generates signal (calls `strategy.generate_signal()`)
  2. Gets drift scores from DriftEngine
  3. Scores strategies on 5 factors (confidence, drift Z-score, direction strength, regime compatibility, non-crowded bonus)
  4. Selects top 1-3 strategies
  5. Computes confidence-weighted allocations
- **Contribution to accuracy**: **Critical** — Determines which strategies get capital. Poor selection = poor predictions.

### 4.2 [`StrategySelector._score_strategies()`](path:quant-system/src/selection/strategy_selector.py&line=130)
- **Line**: 130
- **Type**: Method
- **What it does**: Scores each strategy on 5 weighted factors:
  - Signal confidence (0-30 points)
  - Drift Z-score (0-30 points)
  - Direction strength (0-20 points)
  - Regime compatibility (0-10 points)
  - Non-crowded bonus (0-10 points)
- **Contribution to accuracy**: **High** — The scoring formula directly determines which strategies are selected.

### 4.3 [`StrategySelector._compute_regime_compatibility()`](path:quant-system/src/selection/strategy_selector.py&line=176)
- **Line**: 176
- **Type**: Method
- **What it does**: Uses a hardcoded compatibility matrix to score how well each strategy fits the current market regime.
- **Contribution to accuracy**: **Medium** — The compatibility matrix is static (not learned from data), which limits its effectiveness.

### 4.4 [`StrategySelector._select_top_strategies()`](path:quant-system/src/selection/strategy_selector.py&line=202)
- **Line**: 202
- **Type**: Method
- **What it does**: Sorts strategies by score, filters positive scores, applies min/max constraints (1-3 strategies). Defaults to cash if no valid strategies.
- **Contribution to accuracy**: **Medium** — Simple sorting logic.

### 4.5 [`StrategySelector._compute_weights()`](path:quant-system/src/selection/strategy_selector.py&line=226)
- **Line**: 226
- **Type**: Method
- **What it does**: Computes confidence-weighted allocations for selected strategies. Ensures cash gets minimum allocation.
- **Contribution to accuracy**: **Medium** — Weighting by confidence is reasonable but simple.

### 4.6 [`StrategySelector.get_allocation_summary()`](path:quant-system/src/selection/strategy_selector.py&line=268)
- **Line**: 268
- **Type**: Method
- **What it does**: Returns current weights and signals for the API endpoint.
- **Contribution to accuracy**: **Low** — Reporting only.

---

## 5. ENSEMBLE ENGINE LAYER

### 5.1 [`EnsembleEngine.predict()`](path:quant-system/src/prediction/ensemble_engine.py&line=257)
- **Line**: 257
- **Type**: Method
- **What it does**: The core prediction function. Takes signals from all strategies and produces a single `EnsemblePrediction` with:
  - Action (BUY/SELL/HOLD) based on weighted direction threshold (>0.15)
  - Probability distribution (sigmoid mapping of weighted direction)
  - Expected return with uncertainty bounds
  - Risk classification (low/medium/high)
  - Volatility, liquidity, slippage, execution cost estimates
  - Consensus strength (model agreement)
  - Model contributions (per-model weights)
- **Contribution to accuracy**: **Critical** — This is where individual strategy signals are combined into a single prediction. The quality of the ensemble directly determines prediction accuracy.

### 5.2 [`EnsembleEngine._compute_weights()`](path:quant-system/src/prediction/ensemble_engine.py&line=509)
- **Line**: 509
- **Type**: Method
- **What it does**: Computes normalized weights for active models using:
  1. Base weight × accuracy factor (if enough observations)
  2. Sharpe ratio adjustment
  3. Observation count factor (more data = more trust)
  4. Clamps to [min_weight, max_weight] and re-normalizes
- **Contribution to accuracy**: **High** — Dynamic weighting based on recent performance is a key accuracy driver.

### 5.3 [`EnsembleEngine._update_weights()`](path:quant-system/src/prediction/ensemble_engine.py&line=573)
- **Line**: 573
- **Type**: Method
- **What it does**: Periodically updates model weights based on recent performance (accuracy, average return, consistency). Uses exponential decay to smooth changes.
- **Contribution to accuracy**: **High** — Ensures underperforming models get less weight over time.

### 5.4 [`EnsembleEngine.record_outcome()`](path:quant-system/src/prediction/ensemble_engine.py&line=430)
- **Line**: 430
- **Type**: Method
- **What it does**: Records actual outcome of a prediction. Updates per-model accuracy, Sharpe ratio, and observation count.
- **Contribution to accuracy**: **High** — Without outcome recording, the ensemble cannot learn from its mistakes.

### 5.5 [`EnsembleEngine._compute_consensus()`](path:quant-system/src/prediction/ensemble_engine.py&line=618)
- **Line**: 618
- **Type**: Method
- **What it does**: Computes how much models agree on direction (0.0 = complete disagreement, 1.0 = unanimous). Used to adjust confidence and risk estimates.
- **Contribution to accuracy**: **Medium** — Consensus is a useful signal but the scaling formula is heuristic.

### 5.6 [`EnsembleEngine._estimate_volatility()`](path:quant-system/src/prediction/ensemble_engine.py&line=683)
- **Line**: 683
- **Type**: Method
- **What it does**: Estimates daily volatility from market data returns. Falls back to 2% default.
- **Contribution to accuracy**: **Medium** — Volatility feeds into risk classification and drawdown estimates.

### 5.7 [`EnsembleEngine._estimate_drawdown()`](path:quant-system/src/prediction/ensemble_engine.py&line=696)
- **Line**: 696
- **Type**: Method
- **What it does**: Estimates expected max drawdown from volatility, confidence, and consensus.
- **Contribution to accuracy**: **Low** — Heuristic formula, not data-driven.

### 5.8 [`EnsembleEngine._classify_risk()`](path:quant-system/src/prediction/ensemble_engine.py&line=711)
- **Line**: 711
- **Type**: Method
- **What it does**: Classifies risk as low/medium/high based on volatility, drawdown, and consensus.
- **Contribution to accuracy**: **Low** — Simple threshold-based classification.

### 5.9 [`EnsembleEngine._estimate_liquidity()`](path:quant-system/src/prediction/ensemble_engine.py&line=727)
- **Line**: 727
- **Type**: Method
- **What it does**: Estimates liquidity from volume ratio or average volume. Defaults to 0.8 for crypto majors.
- **Contribution to accuracy**: **Low** — Rough estimate, not exchange-specific.

### 5.10 [`EnsembleEngine._estimate_slippage()`](path:quant-system/src/prediction/ensemble_engine.py&line=757)
- **Line**: 757
- **Type**: Method
- **What it does**: Estimates slippage in bps from volatility and liquidity.
- **Contribution to accuracy**: **Low** — Heuristic formula.

### 5.11 [`EnsembleEngine.get_accuracy()`](path:quant-system/src/prediction/ensemble_engine.py&line=648)
- **Line**: 648
- **Type**: Method
- **What it does**: Returns overall ensemble accuracy metrics.
- **Contribution to accuracy**: **Low** — Reporting only.

---

## 6. PROBABILITY CALIBRATION LAYER

### 6.1 [`ProbabilityCalibrator.calibrate()`](path:quant-system/src/prediction/calibration.py&line=151)
- **Line**: 151
- **Type**: Method
- **What it does**: Main calibration method. Applies Platt scaling (logistic regression) or isotonic regression to raw probability. Falls back to Platt if isotonic has insufficient bins. Decomposes uncertainty into aleatoric (entropy-based) and epistemic (data-amount-based).
- **Contribution to accuracy**: **High** — Calibration ensures that a 70% probability actually means 70% chance. Without calibration, confidence scores are meaningless.

### 6.2 [`ProbabilityCalibrator.record()`](path:quant-system/src/prediction/calibration.py&line=112)
- **Line**: 112
- **Type**: Method
- **What it does**: Records a prediction-outcome pair. Triggers re-fitting every 100 samples.
- **Contribution to accuracy**: **High** — Without recording, the calibrator cannot learn calibration mapping.

### 6.3 [`ProbabilityCalibrator._fit_platt()`](path:quant-system/src/prediction/calibration.py&line=220)
- **Line**: 220
- **Type**: Method
- **What it does**: Fits Platt scaling using Newton-Raphson logistic regression. Finds optimal a, b parameters that map raw probabilities to calibrated ones.
- **Contribution to accuracy**: **High** — Platt scaling is a well-established calibration method.

### 6.4 [`ProbabilityCalibrator._apply_platt()`](path:quant-system/src/prediction/calibration.py&line=270)
- **Line**: 270
- **Type**: Method
- **What it does**: Applies Platt scaling: `1 / (1 + exp(-(a * log(p/(1-p)) + b)))`.
- **Contribution to accuracy**: **High** — Directly transforms raw probabilities.

### 6.5 [`ProbabilityCalibrator._fit_isotonic()`](path:quant-system/src/prediction/calibration.py&line=281)
- **Line**: 281
- **Type**: Method
- **What it does**: Fits isotonic regression bins with PAV (Pool Adjacent Violators) enforcement for monotonicity.
- **Contribution to accuracy**: **High** — Non-parametric calibration that can handle non-linear miscalibration.

### 6.6 [`ProbabilityCalibrator._apply_isotonic()`](path:quant-system/src/prediction/calibration.py&line=342)
- **Line**: 342
- **Type**: Method
- **What it does**: Applies isotonic regression bin mapping.
- **Contribution to accuracy**: **High** — Directly maps raw probabilities through learned bins.

### 6.7 [`ProbabilityCalibrator._decompose_uncertainty()`](path:quant-system/src/prediction/calibration.py&line=360)
- **Line**: 360
- **Type**: Method
- **What it does**: Decomposes uncertainty into aleatoric (irreducible, from entropy) and epistemic (reducible, from data amount).
- **Contribution to accuracy**: **Medium** — Provides insight into whether more data would help.

### 6.8 [`ProbabilityCalibrator.compute_reliability()`](path:quant-system/src/prediction/calibration.py&line=394)
- **Line**: 394
- **Type**: Method
- **What it does**: Computes reliability diagram, Expected Calibration Error (ECE), Maximum Calibration Error (MCE), and Brier score.
- **Contribution to accuracy**: **Medium** — Diagnostic only, doesn't directly improve predictions.

---

## 7. CONTINUOUS LEARNING LAYER

### 7.1 [`ContinuousLearner.record_trade()`](path:quant-system/src/prediction/continuous_learner.py&line=177)
- **Line**: 177
- **Type**: Method
- **What it does**: Records a completed trade. Updates performance metrics, feature importance, checks for drift, and updates leaderboard.
- **Contribution to accuracy**: **High** — Enables the system to learn from past trades.

### 7.2 [`ContinuousLearner._update_performance()`](path:quant-system/src/prediction/continuous_learner.py&line=225)
- **Line**: 225
- **Type**: Method
- **What it does**: Computes accuracy, Sharpe ratio, win rate, profit factor, max drawdown, average return, and confidence calibration for each model.
- **Contribution to accuracy**: **High** — Performance metrics feed into ensemble weighting and drift detection.

### 7.3 [`ContinuousLearner._update_feature_importance()`](path:quant-system/src/prediction/continuous_learner.py&line=335)
- **Line**: 335
- **Type**: Method
- **What it does**: Tracks feature importance using correlation-based method. Features that consistently correlate with positive returns get higher importance.
- **Contribution to accuracy**: **Medium** — Simple heuristic (sign agreement), not true correlation analysis.

### 7.4 [`ContinuousLearner._check_drift()`](path:quant-system/src/prediction/continuous_learner.py&line=399)
- **Line**: 399
- **Type**: Method
- **What it does**: Checks if model performance has drifted significantly from baseline. Triggers retraining when accuracy drops >15%, Sharpe drops >0.5, or confidence calibration degrades.
- **Contribution to accuracy**: **High** — Detects when models are no longer performing as expected.

### 7.5 [`ContinuousLearner.check_retrain_needed()`](path:quant-system/src/prediction/continuous_learner.py&line=461)
- **Line**: 461
- **Type**: Method
- **What it does**: Returns pending retrain triggers that have passed cooldown period.
- **Contribution to accuracy**: **Medium** — Enables automated retraining.

### 7.6 [`ContinuousLearner._update_leaderboard()`](path:quant-system/src/prediction/continuous_learner.py&line=511)
- **Line**: 511
- **Type**: Method
- **What it does**: Ranks models by composite score (accuracy × 0.25 + Sharpe × 0.20 + win_rate × 0.15 + profit_factor × 0.10 + inverse_drawdown × 0.25 + trade_bonus).
- **Contribution to accuracy**: **Medium** — Leaderboard provides visibility but doesn't directly affect predictions.

### 7.7 [`ContinuousLearner.get_feature_importance()`](path:quant-system/src/prediction/continuous_learner.py&line=362)
- **Line**: 362
- **Type**: Method
- **What it does**: Returns top N features by importance score.
- **Contribution to accuracy**: **Low** — Reporting only.

---

## 8. DRIFT DETECTION LAYER

### 8.1 [`DriftEngine.update_expectations()`](path:quant-system/src/expectation/drift_engine.py&line=70)
- **Line**: 70
- **Type**: Method
- **What it does**: Updates drift tracking with new observation. Computes drift = realized_return - expected_return. Calculates exponentially-weighted Z-score with minimum std floor of 0.01.
- **Contribution to accuracy**: **High** — Drift Z-scores directly feed into strategy selection scoring.

### 8.2 [`DriftEngine.calculate_drift()`](path:quant-system/src/expectation/drift_engine.py&line=142)
- **Line**: 142
- **Type**: Method
- **What it does**: Returns current drift statistics for a strategy: drift value, significance (|z| > 1.96), Z-score, expected return, recommended action.
- **Contribution to accuracy**: **High** — Used by strategy selector to score strategies.

### 8.3 [`DriftEngine.get_all_drifts()`](path:quant-system/src/expectation/drift_engine.py&line=173)
- **Line**: 173
- **Type**: Method
- **What it does**: Returns drift statistics for all strategies.
- **Contribution to accuracy**: **High** — Called by strategy selector every prediction tick.

### 8.4 [`DriftEngine.get_strategy_rankings()`](path:quant-system/src/expectation/drift_engine.py&line=180)
- **Line**: 180
- **Type**: Method
- **What it does**: Ranks strategies by drift Z-score descending.
- **Contribution to accuracy**: **Medium** — Used for reporting.

### 8.5 [`DriftEngine._determine_action()`](path:quant-system/src/expectation/drift_engine.py&line=194)
- **Line**: 194
- **Type**: Method
- **What it does**: Maps Z-score to action: MAINTAIN, INCREASE, SLIGHT_INCREASE, REDUCE, SLIGHT_REDUCE.
- **Contribution to accuracy**: **Medium** — Action recommendations feed into strategy selection.

---

## 9. META DRIFT MONITOR LAYER

### 9.1 [`MetaDriftMonitor.record_prediction()`](path:quant-system/src/governance/meta_drift.py&line=69)
- **Line**: 69
- **Type**: Method
- **What it does**: Records a drift prediction and its outcome. Checks if the drift sign was correct. Updates accuracy statistics and checks for meta-drift.
- **Contribution to accuracy**: **Medium** — Monitors the drift detection system itself.

### 9.2 [`MetaDriftMonitor._update_statistics()`](path:quant-system/src/governance/meta_drift.py&line=127)
- **Line**: 127
- **Type**: Method
- **What it does**: Updates current accuracy (30-observation window), baseline accuracy (full history minus recent), and accuracy Z-score.
- **Contribution to accuracy**: **Medium** — Enables meta-drift detection.

### 9.3 [`MetaDriftMonitor._check_meta_drift()`](path:quant-system/src/governance/meta_drift.py&line=157)
- **Line**: 157
- **Type**: Method
- **What it does**: Checks 3 conditions: accuracy Z-score < -2.0, accuracy < 40%, or 10+ consecutive failures.
- **Contribution to accuracy**: **Medium** — When meta-drift triggers, the system should fall back to simpler methods.

---

## 10. ROTATION ENGINE LAYER

### 10.1 [`RotationEngine.update_strategy_performance()`](path:quant-system/src/selection/rotation_engine.py&line=85)
- **Line**: 85
- **Type**: Method
- **What it does**: Records return and score for a strategy in performance history.
- **Contribution to accuracy**: **Medium** — Performance history feeds into rotation decisions.

### 10.2 [`RotationEngine.compute_allocations()`](path:quant-system/src/selection/rotation_engine.py&line=95)
- **Line**: 95
- **Type**: Method
- **What it does**: Computes optimal strategy allocations based on regime, scores, compatibility, risk, and crowding. Uses softmax normalization with min/max constraints.
- **Contribution to accuracy**: **Medium** — Rotation decisions affect which strategies get capital.

### 10.3 [`RotationEngine._score_strategies()`](path:quant-system/src/selection/rotation_engine.py&line=180)
- **Line**: 180
- **Type**: Method
- **What it does**: Scores strategies using weighted formula: 30% base score, 25% regime compatibility, 20% recent performance (decay-weighted), 15% risk, 10% crowding.
- **Contribution to accuracy**: **Medium** — The scoring formula determines rotation behavior.

### 10.4 [`RotationEngine._compute_optimal_allocations()`](path:quant-system/src/selection/rotation_engine.py&line=227)
- **Line**: 227
- **Type**: Method
- **What it does**: Computes capital allocations using softmax normalization with temperature=0.5, then applies min/max constraints and normalizes to sum to 1.0.
- **Contribution to accuracy**: **Medium** — Determines final allocation percentages.

---

## 11. RISK GOVERNOR LAYER

### 11.1 [`RiskGovernor.record_return()`](path:quant-system/src/portfolio/risk_governor.py&line=104)
- **Line**: 104
- **Type**: Method
- **What it does**: Records a periodic return for VaR/CVaR/Sharpe calculations.
- **Contribution to accuracy**: **Low** — Risk monitoring, not prediction.

### 11.2 [`RiskGovernor.record_equity_snapshot()`](path:quant-system/src/portfolio/risk_governor.py&line=110)
- **Line**: 110
- **Type**: Method
- **What it does**: Records equity and exposure snapshots.
- **Contribution to accuracy**: **Low** — Risk monitoring.

### 11.3 [`RiskGovernor.check_limits()`](path:quant-system/src/portfolio/risk_governor.py&line=201+)
- **Line**: ~201
- **Type**: Method
- **What it does**: Checks hard limits (max drawdown 15%, daily loss 5%, weekly loss 10%, max exposure 100%). Can halt trading.
- **Contribution to accuracy**: **Critical for safety** — Prevents catastrophic losses but doesn't directly improve prediction accuracy.

---

## 12. SENTIMENT ANALYSIS LAYER

### 12.1 [`SentimentService.get_sentiment_for_predictions()`](path:quant-system/src/api/services/sentiment_service.py&line=63)
- **Line**: 63
- **Type**: Method
- **What it does**: Returns compact sentiment snapshot for inclusion in prediction responses. Includes overall sentiment score, per-asset scores, trending symbols, and Fear & Greed index.
- **Contribution to accuracy**: **Low** — Currently included in API response but NOT fed into the prediction pipeline. Sentiment data is displayed but not used to adjust predictions.

### 12.2 [`SentimentService.get_openai_sentiment_analysis()`](path:quant-system/src/api/services/sentiment_service.py&line=117)
- **Line**: 117
- **Type**: Method
- **What it does**: Uses OpenAI to analyze sentiment data and produce structured analysis for predictions.
- **Contribution to accuracy**: **Low** — OpenAI analysis is available but NOT currently integrated into the prediction pipeline.

---

## 13. API ENDPOINT LAYER

### 13.1 [`get_predictions()`](path:quant-system/src/api/routes/predictions.py&line=41)
- **Line**: 41
- **Type**: `async def` (FastAPI endpoint)
- **What it does**: Serves prediction data to the frontend. Reads from ALL engine components:
  - Strategy selector (allocation summary, signals)
  - Ensemble engine (prediction, model weights, accuracy)
  - Probability calibrator (calibration status)
  - Continuous learner (trade history, leaderboard, feature importance)
  - Drift engine (drift scores)
  - Meta drift monitor (meta drift status)
  - Position manager (open positions)
  - Rotation engine (rotation allocations)
  - Sentiment service (sentiment analysis)
- **Contribution to accuracy**: **Low** — Reporting only. Does not generate predictions.

### 13.2 [`get_prediction_accuracy()`](path:quant-system/src/api/routes/predictions.py&line=337)
- **Line**: 337
- **Type**: `async def` (FastAPI endpoint)
- **What it does**: Returns accuracy metrics for all models: overall accuracy, win rate, total predictions, meta confidence, per-model breakdowns.
- **Contribution to accuracy**: **Low** — Reporting only.

---

## 14. FRONTEND LAYER (JavaScript)

### 14.1 [`loadPredictions()`](path:quant-system/src/api/static/app.js&line=3718)
- **Line**: 3718
- **Type**: `async function`
- **What it does**: Fetches predictions and accuracy data from API endpoints.
- **Contribution to accuracy**: **None** — Display only.

### 14.2 [`renderPredictions()`](path:quant-system/src/api/static/app.js&line=3733)
- **Line**: 3733
- **Type**: Function
- **What it does**: Renders all prediction UI elements: ensemble summary, calibration status, learning status, signal meters, accuracy cards, prediction table, accuracy table.
- **Contribution to accuracy**: **None** — Display only.

### 14.3 [`startPredictionPolling()`](path:quant-system/src/api/static/app.js&line=3907)
- **Line**: 3907
- **Type**: Function
- **What it does**: Polls predictions every 30 seconds.
- **Contribution to accuracy**: **None** — Display only.

---

## 15. ADDITIONAL SUPPORTING COMPONENTS

### 15.1 [`WebSocketManager.broadcast_portfolio_update()`](path:quant-system/src/api/websocket/manager.py&line=149)
- **Line**: 149
- **Type**: Method
- **What it does**: Broadcasts portfolio updates to WebSocket clients.
- **Contribution to accuracy**: **None** — Real-time display only.

### 15.2 [`WebSocketManager.broadcast_position_update()`](path:quant-system/src/api/websocket/manager.py&line=162)
- **Line**: 162
- **Type**: Method
- **What it does**: Broadcasts position updates to WebSocket clients.
- **Contribution to accuracy**: **None** — Real-time display only.

### 15.3 [`WebSocketManager.broadcast_risk_update()`](path:quant-system/src/api/websocket/manager.py&line=188)
- **Line**: 188
- **Type**: Method
- **What it does**: Broadcasts risk status updates to WebSocket clients.
- **Contribution to accuracy**: **None** — Real-time display only.

---

## SUMMARY: IMPACT ON PREDICTION ACCURACY

| Layer | Functions | Accuracy Impact | Notes |
|-------|-----------|----------------|-------|
| **Orchestrator** | 3 | **Critical** | Without this, nothing runs |
| **Data Ingestion** | 2 (fetch + features) | **Critical** | Garbage in = garbage out |
| **Strategies (6)** | 6 × generate_signal | **High** | Each captures different market patterns |
| **Strategy Selection** | 6 | **Critical** | Determines which strategies get capital |
| **Ensemble Engine** | 11 | **Critical** | Combines signals into single prediction |
| **Probability Calibration** | 8 | **High** | Ensures probabilities are well-calibrated |
| **Continuous Learning** | 7 | **High** | Enables learning from past trades |
| **Drift Detection** | 5 | **High** | Detects when strategies stop working |
| **Meta Drift Monitor** | 3 | **Medium** | Monitors the monitor |
| **Rotation Engine** | 4 | **Medium** | Dynamic allocation adjustments |
| **Risk Governor** | 3 | **Low (safety)** | Prevents catastrophic losses |
| **Sentiment Analysis** | 2 | **Low** | Currently not integrated into predictions |
| **API Endpoints** | 2 | **None** | Reporting only |
| **Frontend** | 3 | **None** | Display only |

### Key Findings for Accuracy Improvement:

1. **Sentiment data is collected but NOT integrated into predictions** — [`SentimentService.get_sentiment_for_predictions()`](path:quant-system/src/api/services/sentiment_service.py&line=63) returns sentiment data that is included in the API response, but it is never fed into the ensemble engine or strategy selector. This is a **missed opportunity** — sentiment could be used as an additional signal or as a confidence modifier.

2. **Regime compatibility matrix is hardcoded** — [`StrategySelector._compute_regime_compatibility()`](path:quant-system/src/selection/strategy_selector.py&line=176) uses a static compatibility matrix. This matrix is not learned from historical data and does not adapt over time. A data-driven approach (e.g., learning regime-strategy performance correlations) would improve accuracy.

3. **Ensemble engine risk/slippage/liquidity estimates are heuristic** — [`EnsembleEngine._estimate_volatility()`](path:quant-system/src/prediction/ensemble_engine.py&line=683), [`_estimate_liquidity()`](path:quant-system/src/prediction/ensemble_engine.py&line=727), and [`_estimate_slippage()`](path:quant-system/src/prediction/ensemble_engine.py&line=757) all use simple heuristic formulas with fallback defaults. These do not use exchange-specific order book data or historical slippage patterns.

4. **Feature importance tracking uses a simple heuristic** — [`ContinuousLearner._update_feature_importance()`](path:quant-system/src/prediction/continuous_learner.py&line=335) uses a sign-agreement heuristic (does the feature direction agree with the return direction?). True correlation analysis or SHAP values would provide more meaningful feature importance.

5. **Cash strategy is critical for risk management** — [`CashStrategy.generate_signal()`](path:quant-system/src/strategies/cash.py&line=35) always returns neutral. It acts as the default allocation when all other strategies have negative drift. This is the most important function for preventing over-trading and reducing drawdowns.

6. **Drift engine uses exponentially-weighted statistics** — [`DriftEngine.update_expectations()`](path:quant-system/src/expectation/drift_engine.py&line=70) uses exponentially-weighted mean and variance with a minimum std floor of 0.01. This is a sound approach but the decay factor and floor value are hardcoded constants that could be optimized.

7. **Meta drift monitor provides second-order feedback** — [`MetaDriftMonitor._check_meta_drift()`](path:quant-system/src/governance/meta_drift.py&line=157) checks if the drift detection system itself is failing. This is a sophisticated feature but the thresholds (Z-score < -2.0, accuracy < 40%, 10+ consecutive failures) are hardcoded.

8. **Probability calibration uses both Platt and isotonic regression** — [`ProbabilityCalibrator._fit_platt()`](path:quant-system/src/prediction/calibration.py&line=220) and [`_fit_isotonic()`](path:quant-system/src/prediction/calibration.py&line=281) provide two complementary calibration methods. This is a strength — Platt handles parametric miscalibration while isotonic handles non-linear miscalibration.

9. **Strategy selection scoring weights are fixed** — [`StrategySelector._score_strategies()`](path:quant-system/src/selection/strategy_selector.py&line=130) uses fixed weights (30/30/20/10/10). These weights could be optimized through backtesting or learned through reinforcement learning.

10. **Continuous learner drift detection uses fixed thresholds** — [`ContinuousLearner._check_drift()`](path:quant-system/src/prediction/continuous_learner.py&line=399) uses hardcoded thresholds (accuracy drop >15%, Sharpe drop >0.5). These could be adaptive based on market volatility.

---

*Document generated for code review purposes. All line numbers refer to the current codebase version.*