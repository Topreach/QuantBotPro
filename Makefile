# =============================================================================
# Quantitative Trading System - Makefile
# =============================================================================

.PHONY: help install dev test lint format clean build run docker-up docker-down

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

# =============================================================================
# Installation
# =============================================================================

install: ## Install production dependencies
	poetry install --no-dev

dev: ## Install development dependencies
	poetry install

update: ## Update dependencies
	poetry update

# =============================================================================
# Testing
# =============================================================================

test: ## Run all tests
	poetry run pytest tests/ -v --cov=src --cov-report=term-missing

test-unit: ## Run unit tests only
	poetry run pytest tests/unit/ -v

test-integration: ## Run integration tests only
	poetry run pytest tests/integration/ -v

test-coverage: ## Run tests with coverage report
	poetry run pytest tests/ -v --cov=src --cov-report=html --cov-report=term

# =============================================================================
# Code Quality
# =============================================================================

lint: ## Run all linters
	poetry run flake8 src/ tests/
	poetry run mypy src/ --ignore-missing-imports
	poetry run black --check src/ tests/

format: ## Format code with black
	poetry run black src/ tests/

type-check: ## Run type checker
	poetry run mypy src/ --ignore-missing-imports

# =============================================================================
# Development
# =============================================================================

clean: ## Clean build artifacts
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	rm -rf __pycache__/
	rm -rf htmlcov/
	rm -rf .coverage
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

run: ## Run the trading system locally
	poetry run python -m src.main

run-ingestion: ## Run data ingestion only
	poetry run python -m src.data.ingestion.runner

run-backtest: ## Run backtest
	poetry run python scripts/backtest.py

run-train: ## Train models
	poetry run python scripts/train.py

run-paper: ## Run paper trading
	poetry run python scripts/paper_trade.py

run-deploy: ## Deploy to production
	poetry run python scripts/deploy.py

# =============================================================================
# Docker
# =============================================================================

build: ## Build Docker images
	docker compose build

docker-up: ## Start all services
	docker compose up -d

docker-down: ## Stop all services
	docker compose down

docker-logs: ## View logs
	docker compose logs -f

docker-restart: ## Restart all services
	docker compose restart

docker-clean: ## Remove all containers and volumes
	docker compose down -v

docker-up-infra: ## Start only infrastructure services (no trading)
	docker compose up -d questdb redis minio vault elasticsearch logstash kibana prometheus grafana

# =============================================================================
# Database
# =============================================================================

db-migrate: ## Run database migrations
	poetry run python scripts/migrate_db.py

db-backup: ## Backup database
	poetry run python scripts/backup_db.py

# =============================================================================
# Infrastructure Setup
# =============================================================================

vault-init: ## Initialize Vault and unseal
	@echo "Initializing Vault..."
	docker exec quant-vault vault operator init -key-shares=1 -key-threshold=1 > .vault-keys 2>&1 || true
	@grep "Unseal Key 1" .vault-keys | awk '{print $$NF}' > .vault-unseal-key
	@grep "Initial Root Token" .vault-keys | awk '{print $$NF}' > .vault-token
	@echo "Vault initialized. Unseal key saved to .vault-unseal-key, token saved to .vault-token"

vault-unseal: ## Unseal Vault
	@echo "Unsealing Vault..."
	-docker exec quant-vault vault operator unseal $$(cat .vault-unseal-key)

minio-create-buckets: ## Create MinIO buckets
	@echo "Creating MinIO buckets..."
	-docker exec quant-minio mc alias set local http://localhost:9000 minioadmin minioadmin
	-docker exec quant-minio mc mb local/quant-models 2>/dev/null || true
	-docker exec quant-minio mc mb local/quant-backups 2>/dev/null || true
	-docker exec quant-minio mc mb local/quant-archives 2>/dev/null || true
	@echo "MinIO buckets created."

feast-apply: ## Apply Feast feature definitions
	poetry run feast --repo-path feature_repo apply

infra-setup: vault-init vault-unseal minio-create-buckets feast-apply ## Full infrastructure setup

# =============================================================================
# Monitoring
# =============================================================================

metrics: ## Export current metrics
	curl -s http://localhost:8000/metrics

health: ## Check system health
	curl -s http://localhost:8000/health | python -m json.tool

grafana-import: ## Import Grafana dashboards
	@echo "Import dashboards at http://localhost:3000 (admin/admin)"

# =============================================================================
# Security
# =============================================================================

generate-key: ## Generate a master encryption key
	python -c "import os; print(os.urandom(32).hex())"

validate-config: ## Validate configuration files
	poetry run python scripts/validate_config.py

audit-verify: ## Verify audit log chain integrity
	poetry run python -c "from src.security.audit_logger import AuditLogger; al = AuditLogger(); print(al.verify_chain())"

# =============================================================================
# Documentation
# =============================================================================

docs: ## Build documentation
	cd docs && make html

docs-serve: ## Serve documentation locally
	cd docs && make serve
