"""
Unit tests for Security (L6) layer.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from security.key_manager import KeyManager
from security.reconciliation import ReconciliationEngine, ReconciliationResult
from security.disaster_recovery import DisasterRecovery, ComponentStatus, FailoverStatus
from security.audit_logger import AuditLogger, AuditEntry


# =============================================================================
# Key Manager Tests
# =============================================================================

class TestKeyManager:
    """Tests for the Key Manager."""

    def setup_method(self):
        self.manager = KeyManager(config={
            "security": {
                "key_management": {
                    "provider": "env",
                    "encryption_enabled": False,
                    "rotation_days": 90,
                }
            }
        })

    def test_initialization(self):
        """Manager should initialize with config."""
        assert self.manager is not None

    def test_load_exchange_keys(self):
        """Should load exchange keys from environment."""
        with patch.dict("os.environ", {
            "BINANCE_API_KEY": "test_key",
            "BINANCE_API_SECRET": "test_secret",
        }, clear=True):
            keys = self.manager.load_exchange_keys(
                "binance",
                api_key_env="BINANCE_API_KEY",
                api_secret_env="BINANCE_API_SECRET",
            )
            assert keys is not None
            assert keys["api_key"] == "test_key"
            assert keys["api_secret"] == "test_secret"

    def test_load_exchange_keys_missing(self):
        """Missing keys should raise KeyNotFoundError."""
        with patch.dict("os.environ", {}, clear=True):
            with pytest.raises(Exception):
                self.manager.load_exchange_keys(
                    "binance",
                    api_key_env="BINANCE_API_KEY",
                    api_secret_env="BINANCE_API_SECRET",
                )

    def test_validate_keys(self):
        """Should validate key format."""
        # First load keys so they exist
        with patch.dict("os.environ", {
            "BINANCE_API_KEY": "test_key_123",
            "BINANCE_API_SECRET": "test_secret_456",
        }, clear=True):
            self.manager.load_exchange_keys(
                "binance",
                api_key_env="BINANCE_API_KEY",
                api_secret_env="BINANCE_API_SECRET",
            )
            valid, msg = self.manager.validate_keys("binance")
            assert valid is True

    def test_validate_keys_empty(self):
        """Empty keys should be invalid."""
        valid, msg = self.manager.validate_keys("nonexistent")
        assert valid is False

    def test_needs_rotation(self):
        """Should detect when keys need rotation."""
        # Load keys first
        with patch.dict("os.environ", {
            "BINANCE_API_KEY": "test_key_123",
            "BINANCE_API_SECRET": "test_secret_456",
        }, clear=True):
            self.manager.load_exchange_keys(
                "binance",
                api_key_env="BINANCE_API_KEY",
                api_secret_env="BINANCE_API_SECRET",
            )
            # Manually set stored_at timestamp far in the past
            import time
            self.manager._key_store["binance"]["stored_at"] = time.time() * 1000 - 86400 * 100 * 1000
            assert self.manager.needs_rotation("binance")

    def test_no_rotation_needed(self):
        """Recent keys should not need rotation."""
        with patch.dict("os.environ", {
            "BINANCE_API_KEY": "test_key_123",
            "BINANCE_API_SECRET": "test_secret_456",
        }, clear=True):
            self.manager.load_exchange_keys(
                "binance",
                api_key_env="BINANCE_API_KEY",
                api_secret_env="BINANCE_API_SECRET",
            )
            assert not self.manager.needs_rotation("binance")

    def test_clear_keys(self):
        """Clear should remove all stored keys."""
        with patch.dict("os.environ", {
            "BINANCE_API_KEY": "test_key",
            "BINANCE_API_SECRET": "test_secret",
        }, clear=True):
            self.manager.load_exchange_keys(
                "binance",
                api_key_env="BINANCE_API_KEY",
                api_secret_env="BINANCE_API_SECRET",
            )
            self.manager.clear_keys()
            # After clearing, validate should fail
            valid, msg = self.manager.validate_keys("binance")
            assert valid is False


# =============================================================================
# Reconciliation Engine Tests
# =============================================================================

class TestReconciliationEngine:
    """Tests for the Reconciliation Engine."""

    def setup_method(self):
        self.engine = ReconciliationEngine(config={
            "security": {
                "reconciliation": {
                    "discrepancy_threshold_pct": 0.01,
                    "check_interval_minutes": 5,
                }
            }
        })

    def test_initialization(self):
        """Engine should initialize with config."""
        assert self.engine is not None

    @pytest.mark.asyncio
    async def test_reconcile_trades_match(self):
        """Matching trades should pass reconciliation."""
        local_trades = [
            {"id": "1", "symbol": "BTC/USDT", "side": "buy", "price": 50000.0, "amount": 0.5, "fee": 10.0},
        ]
        exchange_trades = [
            {"id": "1", "symbol": "BTC/USDT", "side": "buy", "price": 50000.0, "amount": 0.5, "fee": 10.0},
        ]
        result = await self.engine.reconcile_trades("BTC/USDT", local_trades, exchange_trades)
        assert result.passed
        assert result.discrepancy == 0.0

    @pytest.mark.asyncio
    async def test_reconcile_trades_mismatch(self):
        """Mismatched trades should fail reconciliation."""
        local_trades = [
            {"id": "1", "symbol": "BTC/USDT", "side": "buy", "price": 50000.0, "amount": 0.5, "fee": 10.0},
        ]
        exchange_trades = [
            {"id": "1", "symbol": "BTC/USDT", "side": "buy", "price": 51000.0, "amount": 0.5, "fee": 10.0},
        ]
        result = await self.engine.reconcile_trades("BTC/USDT", local_trades, exchange_trades)
        assert not result.passed
        assert result.discrepancy != 0.0

    @pytest.mark.asyncio
    async def test_reconcile_positions_match(self):
        """Matching positions should pass reconciliation."""
        local_positions = {"quantity": 0.5, "entry_price": 50000.0}
        exchange_positions = {"size": 0.5, "entry_price": 50000.0}
        result = await self.engine.reconcile_positions("BTC/USDT", local_positions, exchange_positions)
        assert result.passed

    @pytest.mark.asyncio
    async def test_reconcile_positions_mismatch(self):
        """Mismatched positions should fail reconciliation."""
        local_positions = {"quantity": 0.5, "entry_price": 50000.0}
        exchange_positions = {"size": 0.3, "entry_price": 50000.0}
        result = await self.engine.reconcile_positions("BTC/USDT", local_positions, exchange_positions)
        assert not result.passed

    @pytest.mark.asyncio
    async def test_reconcile_balance(self):
        """Balance reconciliation should detect discrepancies."""
        result = await self.engine.reconcile_balance(
            "USDT",
            50000.0,
            50000.0,
        )
        assert result.passed

    @pytest.mark.asyncio
    async def test_get_recent_results(self):
        """Should track reconciliation results."""
        local = [{"id": "1", "symbol": "BTC/USDT", "side": "buy", "price": 50000.0, "amount": 0.5, "fee": 10.0}]
        exchange = [{"id": "1", "symbol": "BTC/USDT", "side": "buy", "price": 50100.0, "amount": 0.5, "fee": 10.0}]
        await self.engine.reconcile_trades("BTC/USDT", local, exchange)
        results = self.engine.get_recent_results()
        assert len(results) > 0

    def test_get_summary(self):
        """Summary should contain all reconciliation stats."""
        summary = self.engine.get_summary()
        assert "total_checks" in summary
        assert "passed" in summary
        assert "failed" in summary


# =============================================================================
# Disaster Recovery Tests
# =============================================================================

class TestDisasterRecovery:
    """Tests for the Disaster Recovery module."""

    def setup_method(self):
        self.dr = DisasterRecovery(config={
            "security": {
                "disaster_recovery": {
                    "exchange_priority": ["binance", "okx", "coinbase"],
                    "rto_seconds": 300,
                    "rpo_seconds": 60,
                    "health_check_interval": 30,
                }
            }
        })

    def test_initialization(self):
        """DR should initialize with config."""
        assert self.dr is not None

    def test_component_health_check(self):
        """Should check component health."""
        self.dr.register_component("exchange_client", initial_status=ComponentStatus.HEALTHY)
        status = self.dr.get_component_status("exchange_client")
        assert status == ComponentStatus.HEALTHY

    def test_attempt_recovery(self):
        """Should attempt recovery with backoff."""
        self.dr.register_component("exchange_client", initial_status=ComponentStatus.HEALTHY)
        # attempt_recovery is async, but we can test it returns a coroutine
        import asyncio
        try:
            loop = asyncio.get_event_loop()
            result = loop.run_until_complete(self.dr.attempt_recovery("exchange_client"))
            assert isinstance(result, bool)
        except RuntimeError:
            # If we're in an async context, just verify it's awaitable
            coro = self.dr.attempt_recovery("exchange_client")
            assert hasattr(coro, "__await__")

    def test_check_rto_compliance(self):
        """Should check RTO compliance."""
        import time
        failure_time = time.time() - 100
        recovery_time = time.time()
        compliant = self.dr.check_rto_compliance(failure_time, recovery_time)
        assert isinstance(compliant, bool)

    def test_get_status(self):
        """Status should contain all component statuses."""
        self.dr.register_component("exchange_client", initial_status=ComponentStatus.HEALTHY)
        self.dr.register_component("questdb", initial_status=ComponentStatus.HEALTHY)
        status = self.dr.get_status()
        assert "component_status" in status
        assert "exchange_client" in status["component_status"]
        assert "questdb" in status["component_status"]


# =============================================================================
# Audit Logger Tests
# =============================================================================

class TestAuditLogger:
    """Tests for the Audit Logger."""

    def setup_method(self):
        import tempfile
        self.tmpdir = tempfile.mkdtemp()
        self.logger = AuditLogger(
            log_dir=self.tmpdir,
            config={
                "max_entries_per_file": 100,
                "hash_algorithm": "sha256",
            },
        )

    def teardown_method(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_initialization(self):
        """Logger should initialize with config."""
        assert self.logger is not None

    def test_log_entry(self):
        """Should log an audit entry."""
        entry = self.logger.log(
            event_type="order",
            action="create",
            actor="system",
            resource="order_1",
            details={"symbol": "BTC/USDT", "side": "buy", "quantity": 0.5},
        )
        assert entry.event_type == "order"
        assert entry.action == "create"
        assert entry.actor == "system"
        assert entry.hash is not None

    def test_hash_chaining(self):
        """Each entry should include previous entry's hash."""
        entry1 = self.logger.log("order", "create", "system", "order_1", {})
        entry2 = self.logger.log("order", "cancel", "system", "order_1", {})
        assert entry2.previous_hash == entry1.hash
        # First entry uses genesis hash ("0" * 64)
        assert entry1.previous_hash == "0" * 64

    def test_verify_chain(self):
        """Should verify the integrity of the audit chain."""
        self.logger.log("order", "create", "system", "order_1", {})
        self.logger.log("order", "cancel", "system", "order_1", {})
        # In-memory verification should pass
        result = self.logger.verify_chain()
        assert isinstance(result, dict)
        assert result.get("verified", False) is True

    def test_query_by_event_type(self):
        """Should query entries by event type."""
        self.logger.log("order", "create", "system", "order_1", {})
        self.logger.log("trade", "fill", "system", "trade_1", {})
        results = self.logger.query(event_type="order")
        assert len(results) == 1
        assert results[0]["event_type"] == "order"

    def test_query_by_actor(self):
        """Should query entries by actor."""
        self.logger.log("order", "create", "system", "order_1", {})
        self.logger.log("order", "create", "user", "order_2", {})
        results = self.logger.query(actor="system")
        assert len(results) == 1

    def test_export_json(self):
        """Should export entries as JSON."""
        import os
        self.logger.log("order", "create", "system", "order_1", {})
        export_path = os.path.join(self.tmpdir, "export.json")
        result = self.logger.export(export_path, format="json")
        assert result is True
        assert os.path.exists(export_path)

    def test_export_csv(self):
        """Should export entries as CSV."""
        import os
        self.logger.log("order", "create", "system", "order_1", {})
        export_path = os.path.join(self.tmpdir, "export.csv")
        result = self.logger.export(export_path, format="csv")
        assert result is True
        assert os.path.exists(export_path)
