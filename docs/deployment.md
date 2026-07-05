# Deployment Guide

## Prerequisites

- Docker & Docker Compose v2.0+
- Python 3.11+
- Poetry 1.7+
- 8GB+ RAM (16GB recommended)
- 50GB+ free disk space

## Quick Start

### 1. Clone and Configure

```bash
git clone <repository-url>
cd quant-system

# Copy environment template
cp .env.example .env

# Edit .env with your API keys
# Required: At least one exchange API key
```

### 2. Development Setup

```bash
# Install dependencies
poetry install

# Activate virtual environment
poetry shell

# Run in development mode
make run-dev
```

### 3. Production Deployment

```bash
# Build and start all services
docker-compose up -d

# Monitor logs
docker-compose logs -f trading-engine

# Check health
curl http://localhost:8000/health
```

## Service Ports

| Service | Port | Description |
|---------|------|-------------|
| Trading Engine | 8000 | Main application |
| QuestDB | 9000 | Web console |
| QuestDB ILP | 9009 | InfluxDB Line Protocol |
| QuestDB PG | 8812 | PostgreSQL wire protocol |
| Redis | 6379 | Caching & message broker |
| Prometheus | 9090 | Metrics collection |
| Grafana | 3000 | Dashboards |
| Jupyter | 8888 | Development notebooks |

## Environment Variables

### Required
- `BINANCE_API_KEY` / `BINANCE_API_SECRET`: Binance API credentials
- `ENVIRONMENT`: `development` or `production`

### Optional
- `OKX_API_KEY` / `OKX_API_SECRET`: OKX exchange
- `COINBASE_API_KEY` / `COINBASE_API_SECRET`: Coinbase exchange
- `QUESTDB_HOST` / `QUESTDB_PORT`: QuestDB connection
- `REDIS_HOST` / `REDIS_PORT`: Redis connection
- `SLACK_WEBHOOK_URL`: Alert notifications
- `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID`: Telegram alerts

## Monitoring

### Grafana Dashboard
Access at `http://localhost:3000` (default credentials: admin/admin)

Pre-built dashboards include:
- Portfolio Overview (value, drawdown, P&L)
- Execution Analytics (fill rate, slippage, latency)
- Risk Metrics (exposure, concentration, breaches)
- System Health (component status, resource usage)

### Prometheus Alerts
Alert rules are configured in `deploy/alerts.yml`:
- **SystemDown**: Component unavailable > 60s
- **HighDrawdown**: Portfolio drawdown > 10%
- **CriticalDrawdown**: Portfolio drawdown > 15%
- **HighSlippage**: Execution slippage > 10 bps
- **DataStall**: No new data > 60s

## CI/CD Pipeline

The GitHub Actions workflow (`.github/workflows/ci.yml`) includes:
1. **Lint**: Black, isort, flake8, mypy
2. **Test**: Unit + integration tests with coverage
3. **Security**: Bandit + Safety scans
4. **Docker**: Build and push to GHCR

## Production Considerations

### Security
- API keys stored encrypted at rest (AES-256-GCM)
- All secrets loaded from environment variables
- Audit logging with cryptographic chain verification
- Automatic key rotation every 90 days

### High Availability
- Exchange failover with priority-based selection
- QuestDB replication for data durability
- Redis persistence for state recovery
- Health checks with automatic recovery attempts

### Performance
- Numba JIT acceleration for feature computation
- Async I/O throughout the stack
- Connection pooling for database access
- Rate limiting for exchange API calls

## Troubleshooting

### Common Issues

1. **QuestDB connection refused**
   - Ensure QuestDB container is running: `docker-compose ps`
   - Check QuestDB logs: `docker-compose logs questdb`

2. **Exchange API errors**
   - Verify API keys in `.env`
   - Check exchange status page
   - Ensure IP is whitelisted

3. **High memory usage**
   - Reduce `buffer_size` in config
   - Adjust QuestDB memory limits in docker-compose.yml
   - Monitor with `docker stats`

### Logs

```bash
# All services
docker-compose logs -f

# Specific service
docker-compose logs -f trading-engine

# Application logs (when running natively)
tail -f data/logs/trading_system.log
tail -f data/logs/trading_system.error.log
```
