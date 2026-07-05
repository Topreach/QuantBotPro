# Quant System Architecture

## Overview

The Quant System is a production-ready quantitative crypto trading platform built on a 7-layer adaptive architecture. Each layer has distinct responsibilities and communicates through well-defined interfaces.

## Architecture Layers

```
┌──────────────────────────────────────────────────────────────────┐
│  L7: Monitoring & Observability                                  │
│  (Metrics, Alerts, Health Checks, Structured Logging)            │
├──────────────────────────────────────────────────────────────────┤
│  L6: Security & Operations                                       │
│  (Key Management, Reconciliation, Disaster Recovery, Audit)      │
├──────────────────────────────────────────────────────────────────┤
│  L5: Governance                                                  │
│  (Model Registry, Meta-Drift, Kill Switch)                       │
├──────────────────────────────────────────────────────────────────┤
│  L4: Execution Engine                                            │
│  (Exchange Client, Slippage Model, TWAP/VWAP/Iceberg/Adapt)     │
├──────────────────────────────────────────────────────────────────┤
│  L3: Portfolio & Risk                                            │
│  (Allocator, Risk Governor, Position Manager, Risk Engine)       │
├──────────────────────────────────────────────────────────────────┤
│  L2: Expectation & Selection                                     │
│  (EDM, Conditional Model, Crowding Detector, Selector,           │
│   Significance Tester, Rotation Engine)                           │
├──────────────────────────────────────────────────────────────────┤
│  L1: Regime Detection & Strategies                               │
│  (Bayesian GMM, Structural Breaks, Regime Classifier,            │
│   6 Strategy Families)                                           │
├──────────────────────────────────────────────────────────────────┤
│  L0: Data Pipeline                                               │
│  (Exchange Connectors, Data Gate, Outlier Detector,              │
│   Feature Engine, Feature Store, Timeseries DB, Object Store)    │
└──────────────────────────────────────────────────────────────────┘
```

## Layer Details

### L0: Data Pipeline
- **Exchange Connectors**: Abstract interface with Binance, OKX, Coinbase implementations (WebSocket + REST)
- **Data Quality Gate**: 8 validation checks (timestamp, price, volume, spread, etc.)
- **Outlier Detector**: Multi-method outlier detection (Z-score, IQR, MAD, Isolation Forest) with consensus voting
- **Feature Engine**: 60+ features with Numba JIT acceleration
- **Feature Store**: Feast-based feature serving with Redis online store and Parquet offline store
- **Timeseries DB**: QuestDB with Parquet fallback for historical data
- **Object Store**: S3/MinIO for model artifacts, backups, and archives with AES-256 encryption

### L1: Regime Detection & Strategies
- **Bayesian GMM**: Probabilistic regime detection with uncertainty quantification
- **Structural Breaks**: CUSUM (real-time) + Bayesian change point (retrospective)
- **Regime Classifier**: Ensemble classifier combining GMM probabilities with structural break signals
- **6 Strategy Families**: Momentum, Mean Reversion, Liquidation Harvesting, Basis Carry, Gamma Scalping, Cash

### L2: Expectation & Selection
- **Conditional Model**: XGBoost + LightGBM ensemble with uncertainty estimation
- **Drift Engine**: Z-score significance testing for expectation drift
- **Significance Tester**: Statistical hypothesis testing (Z-test, t-test, bootstrap, Bayesian, Mann-Whitney) with multiple testing correction
- **Crowding Detector**: OI, funding rate, volume concentration metrics
- **Strategy Selector**: Drift-aware allocation with regime compatibility
- **Rotation Engine**: Multi-factor strategy rotation scoring (base, regime, performance, risk, crowding) with cooldown mechanism

### L3: Portfolio & Risk
- **Allocator**: Uncertainty-aware position sizing (Kelly-inspired)
- **Risk Governor**: Independent hard limits (15% DD, 5% daily, 10% weekly)
- **Risk Engine**: EWMA covariance estimation, VaR/CVaR (4 methods), stress testing (7 scenarios), risk parity optimization
- **Position Manager**: Full position lifecycle tracking

### L4: Execution Engine
- **Exchange Client**: CCXT wrapper with rate limiting and order management
- **Slippage Model**: Almgren-Chriss square-root impact model
- **Execution Algorithms**: TWAP, VWAP, Iceberg, Adaptive
- **Order Manager**: Central orchestrator with pre-trade validation and execution algorithm dispatch

### L5: Governance
- **Model Registry**: Version management with automatic retirement and performance degradation detection
- **Meta-Drift**: Second-order drift monitoring with confidence scoring and fallback triggers
- **Kill Switch**: Emergency stop with graceful position unwind and restart capability

### L6: Security & Operations
- **Key Manager**: AES-256-GCM encryption for API keys with Vault/AWS KMS integration
- **Reconciliation**: Trade-by-trade, position-level, balance, and fee verification
- **Disaster Recovery**: Exchange failover with RTO/RPO tracking and component status monitoring
- **Audit Logger**: SHA-256 cryptographic chaining with chain verification and export

### L7: Monitoring & Observability
- **Metrics Collector**: Prometheus-compatible metrics (Counter, Gauge, Histogram) with system metrics
- **Alert Manager**: Multi-channel alert routing (log, console, email, slack, pagerduty) with deduplication and escalation
- **Health Checker**: Component-level health with dependency tracking and configurable intervals
- **Structured Logger**: JSON-structured logging with rotation, component filtering, and log summary

## Key Design Principles

1. **Uncertainty Quantification**: Every prediction includes uncertainty bounds
2. **Independent Risk Layer**: Risk Governor cannot be overridden by strategy logic
3. **Defense in Depth**: Multiple layers of validation and verification
4. **Tamper-Evident Audit**: Cryptographic chain ensures log integrity
5. **Graceful Degradation**: System continues operating with reduced functionality
6. **Adaptive Behavior**: EDM continuously monitors and adjusts expectations
7. **Consensus-Based Detection**: Outlier detection uses multi-method consensus to reduce false positives
8. **Statistical Rigor**: All significance tests include multiple testing correction and bootstrap validation

## Data Flow

```
Exchange → Data Gate → Outlier Detector → Feature Engine → Feature Store
                                                                ↓
                                                         Regime Detector
                                                         (GMM + Breaks + Classifier)
                                                                ↓
                                                         Strategy Signals
                                                         (6 Strategy Families)
                                                                ↓
                                                         EDM + Crowding Check
                                                         + Significance Tester
                                                                ↓
                                                         Strategy Selector
                                                         + Rotation Engine
                                                                ↓
                                                         Allocator → Risk Governor
                                                         → Risk Engine (VaR/Stress)
                                                                ↓
                                                         Order Manager
                                                         → Execution Algorithm
                                                         → Exchange Client
                                                                ↓
                                                         Position Manager
                                                         → Reconciliation
                                                         → Audit Logger
```

## Configuration

The system uses a hierarchical YAML configuration system:
- `config/base.yaml`: Base configuration for all environments
- `config/development.yaml`: Development overrides (relaxed limits)
- `config/production.yaml`: Production overrides (strict limits)

Configuration is loaded via the `ConfigLoader` singleton with deep-merge semantics.

## Infrastructure

### Docker Services
- **trading-engine**: Core trading loop (7-layer system)
- **api**: REST API for mobile app backend
- **nginx**: Reverse proxy with SSL termination
- **data-ingestion**: Market data ingestion workers
- **feature-computation**: Feature engineering workers
- **questdb**: Time-series database
- **redis**: Caching and rate limiting
- **minio**: S3-compatible object storage
- **vault**: Secrets management
- **elasticsearch**: Log aggregation
- **logstash**: Log shipping and transformation
- **kibana**: Log visualization
- **prometheus**: Metrics collection
- **grafana**: Metrics visualization

### External Dependencies
- **Feast Feature Store**: Online (Redis) + Offline (Parquet/S3) feature serving
- **MinIO/S3**: Model artifact storage, backups, archives
- **Vault**: API key encryption and secrets management
- **ELK Stack**: Centralized logging and monitoring
