# Next Phase Roadmap: From 9.7 → 10.0

> **Goal**: Move beyond prediction algorithms to infrastructure that demonstrates reliability, measurable performance, and production readiness.

---

## Priority 1: Walk-Forward Validation Framework

**Why**: Single historical split can overfit. Rolling windows provide realistic performance estimates across changing market conditions.

**Implementation**:
- Create `validation/walk_forward.py` with `WalkForwardValidator` class
- Rolling windows: train on N periods, test on 1 period, slide forward
- Metrics tracked per window: accuracy, Sharpe, max drawdown, calibration error
- Output: stability metrics (mean, std across windows), performance degradation detection

**Files to create**: `quant-system/src/validation/__init__.py`, `quant-system/src/validation/walk_forward.py`

---

## Priority 2: Prediction Audit Database

**Why**: Every prediction must be reproducible and analyzable for debugging, research, and regulatory compliance.

**Implementation**:
- Create `audit/prediction_audit.py` with `PredictionAudit` class
- SQLite or JSON-based storage per prediction:
  - Timestamp, asset, features snapshot, regime, sentiment
  - Strategy outputs, meta-learner output, confidence score
  - Final decision, actual outcome, PnL, error classification
- Query interface: filter by date range, asset, error type, regime

**Files to create**: `quant-system/src/audit/__init__.py`, `quant-system/src/audit/prediction_audit.py`

---

## Priority 3: Automatic Hyperparameter Optimization

**Why**: Manual tuning of 12+ adaptive controller parameters, strategy thresholds, and ensemble settings is suboptimal.

**Implementation**:
- Create `optimization/hyperopt.py` with `HyperparameterOptimizer` class
- Bayesian optimization (scikit-optimize) or evolutionary search (DEAP)
- Search space: strategy selection thresholds, confidence thresholds, ensemble blending ratios, meta-learner settings, drift detection thresholds, adaptive controller parameters
- Objective: maximize Sharpe ratio or Calibration score over validation window

**Files to create**: `quant-system/src/optimization/__init__.py`, `quant-system/src/optimization/hyperopt.py`

---

## Priority 4: Online Learning

**Why**: Batch retraining is slow. Incremental updates reduce latency and keep models current.

**Implementation**:
- Add `partial_fit()` or `update()` methods to `MetaLearner`
- Use online learning algorithms (SGDClassifier, PassiveAggressiveClassifier)
- Maintain a sliding window of recent training examples
- Decay old samples exponentially

**Files to modify**: `quant-system/src/prediction/meta_learner.py`

---

## Priority 5: Multi-Horizon Prediction

**Why**: Single-horizon forecasts miss cross-timeframe dynamics. Consensus across horizons improves decision quality.

**Implementation**:
- Extend `EnsembleEngine.predict()` to accept `horizon` parameter
- Run prediction pipeline at 5min, 15min, 1hr, 4hr, daily horizons
- Aggregate into multi-horizon consensus signal
- Store per-horizon predictions in audit database

**Files to modify**: `quant-system/src/prediction/ensemble_engine.py`, `quant-system/src/api/server.py`

---

## Priority 6: Cross-Asset Intelligence

**Why**: Markets influence each other. Bitcoin affects altcoins, equities affect crypto, dollar affects risk assets.

**Implementation**:
- Create `features/cross_asset.py` with `CrossAssetFeatureEngine` class
- Features: BTC dominance, ETH/BTC ratio, equity index correlation, DXY correlation, bond yield correlation
- Inject cross-asset features into the feature pipeline
- Track cross-asset regime (risk-on, risk-off, mixed)

**Files to create**: `quant-system/src/data/features/cross_asset.py`

---

## Priority 7: Execution Intelligence

**Why**: Prediction quality alone is not enough. Execution quality determines realized PnL.

**Implementation**:
- Enhance `execution/slippage_model.py` with dynamic position sizing
- Add order slicing (TWAP, VWAP) to `execution/exchange_client.py`
- Add spread-aware execution and slippage monitoring
- Track execution cost vs. estimated cost for feedback loop

**Files to modify**: `quant-system/src/execution/slippage_model.py`, `quant-system/src/execution/exchange_client.py`

---

## Priority 8: Self-Evaluation Dashboard

**Why**: Model health must be continuously monitored to detect degradation early.

**Implementation**:
- Create monitoring endpoints in `api/routes/health.py`:
  - Win rate, precision, recall, calibration error, Brier score
  - Sharpe ratio, max drawdown, strategy health, regime distribution
  - Drift alerts, confidence reliability
- Add real-time dashboard widgets in `api/static/app.js`
- Add alerting thresholds with configurable notifications

**Files to modify**: `quant-system/src/api/routes/health.py`, `quant-system/src/api/static/app.js`

---

## Priority 9: Model Versioning

**Why**: Models should be treated like software releases for safe experimentation and rollback.

**Implementation**:
- Create `governance/model_registry.py` with `ModelRegistry` class
- Store per-version: training period, features used, hyperparameters, performance metrics, deployment date
- Support rollback to previous version
- Track which version generated each prediction in audit database

**Files to create**: `quant-system/src/governance/model_registry.py`

---

## Priority 10: Portfolio-Level Intelligence

**Why**: Per-asset predictions are insufficient. The system needs portfolio-level awareness.

**Implementation**:
- Create `portfolio/portfolio_optimizer.py` with `PortfolioOptimizer` class
- Track correlation between current positions
- Monitor concentration risk (sector, factor, asset)
- Rebalance capital allocation based on conviction scores
- Add portfolio-level risk metrics to risk governor

**Files to create**: `quant-system/src/portfolio/portfolio_optimizer.py`

---

## Before Commercial Release Checklist

- [ ] Backtests with realistic transaction costs and slippage
- [ ] Walk-forward testing over multiple market cycles (2017-2018, 2020, 2021-2022, 2023)
- [ ] Extended paper trading period (30+ days) comparing predicted vs. realized outcomes
- [ ] Model drift monitoring, calibration tracking, confidence reliability
- [ ] Operational safeguards: rate limits, retries, failover, monitoring, logging
- [ ] Prediction audit database with full traceability
- [ ] Documentation: architecture, deployment, risk manual, API reference
