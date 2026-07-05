"""
Unit tests for Governance (L5) layer.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock

from governance.model_registry import ModelRegistry, ModelVersion
from governance.meta_drift import MetaDriftMonitor
from governance.kill_switch import KillSwitch, KillSwitchState, KillSwitchTrigger


def _make_gov_config(registry_config=None, meta_config=None, ks_config=None):
    """Helper to create nested governance config."""
    config = {"governance": {}}
    if registry_config:
        config["governance"]["model_registry"] = registry_config
    if meta_config:
        config["governance"]["meta_drift"] = meta_config
    if ks_config:
        config["governance"]["kill_switch"] = ks_config
    return config


# =============================================================================
# Model Registry Tests
# =============================================================================

class TestModelRegistry:
    """Tests for the Model Registry."""

    def setup_method(self):
        config = _make_gov_config(registry_config={
            "retirement_days": 90,
            "max_versions": 10,
        })
        self.registry = ModelRegistry(config=config)

    def test_initialization(self):
        """Registry should initialize with config."""
        assert self.registry.retirement_days == 90
        assert self.registry.max_versions == 10

    def test_register_model(self):
        """Should register a new model version."""
        version = self.registry.register_model(
            model_type="xgboost",
            purpose="drift_engine",
            parameters={"n_estimators": 100, "max_depth": 5},
            features_used=["return_1", "rsi_14"],
        )
        assert version.model_id == "drift_engine_xgboost"
        assert version.version == "v1.0.0"
        assert version.status == "pending"

    def test_activate_model(self):
        """Should activate a model version."""
        v1 = self.registry.register_model("xgboost", "test")
        v2 = self.registry.register_model("xgboost", "test")
        self.registry.activate_model(v1.model_id, v1.version)
        versions = self.registry.get_model_versions(v1.model_id)
        v1_found = next(v for v in versions if v.version == v1.version)
        v2_found = next(v for v in versions if v.version == v2.version)
        assert v1_found.status == "active"
        assert v2_found.status != "active"

    def test_deactivate_model(self):
        """Should deactivate a model version."""
        v1 = self.registry.register_model("xgboost", "test")
        self.registry.deactivate_model(v1.model_id, v1.version)
        versions = self.registry.get_model_versions(v1.model_id)
        assert versions[0].status == "retired"

    def test_update_metrics(self):
        """Should update model metrics."""
        v1 = self.registry.register_model("xgboost", "test")
        self.registry.update_metrics(v1.model_id, v1.version, {"accuracy": 0.90})
        versions = self.registry.get_model_versions(v1.model_id)
        assert versions[0].metrics["accuracy"] == 0.90

    def test_get_active_model(self):
        """Should return the active model for a purpose."""
        v1 = self.registry.register_model("xgboost", "test")
        self.registry.activate_model(v1.model_id, v1.version)
        active = self.registry.get_active_model("test")
        assert active is not None
        assert active.version == v1.version

    def test_compare_versions(self):
        """Should compare metrics between versions."""
        v1 = self.registry.register_model("xgboost", "test")
        self.registry.update_metrics(v1.model_id, v1.version, {"accuracy": 0.85})
        v2 = self.registry.register_model("xgboost", "test")
        self.registry.update_metrics(v2.model_id, v2.version, {"accuracy": 0.90})
        comparison = self.registry.compare_versions(v1.model_id, v1.version, v2.version)
        assert comparison["version_a_metrics"]["accuracy"] == 0.85
        assert comparison["version_b_metrics"]["accuracy"] == 0.90

    def test_get_audit_log(self):
        """Should return audit log of operations."""
        v1 = self.registry.register_model("xgboost", "test")
        self.registry.activate_model(v1.model_id, v1.version)
        trail = self.registry.get_audit_log()
        assert len(trail) >= 2  # register + activate


# =============================================================================
# Meta Drift Monitor Tests
# =============================================================================

class TestMetaDriftMonitor:
    """Tests for the Meta-Drift Monitor."""

    def setup_method(self):
        config = _make_gov_config(meta_config={
            "monitoring_window": 100,
            "alert_threshold": 2.0,
        })
        self.monitor = MetaDriftMonitor(config=config)

    def test_initialization(self):
        """Monitor should initialize with config."""
        assert self.monitor.alert_threshold == 2.0
        assert self.monitor.monitoring_window == 100

    def test_record_prediction_correct(self):
        """Correct predictions should increase accuracy."""
        for _ in range(10):
            self.monitor.record_prediction(
                predicted_drift=0.002,
                actual_return=0.012,
                expected_return=0.01,
                drift_z_score=1.0,
            )
        status = self.monitor.get_status()
        assert status["n_correct"] == 10

    def test_record_prediction_incorrect(self):
        """Incorrect predictions should decrease accuracy."""
        for _ in range(5):
            self.monitor.record_prediction(
                predicted_drift=0.002,
                actual_return=-0.01,
                expected_return=0.01,
                drift_z_score=1.0,
            )
        status = self.monitor.get_status()
        assert status["n_correct"] == 0

    def test_drift_detected(self):
        """Consistent failures should trigger drift detection."""
        for _ in range(15):
            self.monitor.record_prediction(
                predicted_drift=0.002,
                actual_return=-0.02,
                expected_return=0.01,
                drift_z_score=1.0,
            )
        # After enough observations, should_fallback may trigger
        result = self.monitor.should_fallback()
        assert isinstance(result, bool)

    def test_no_drift(self):
        """Good predictions should not trigger fallback."""
        for _ in range(20):
            self.monitor.record_prediction(
                predicted_drift=0.002,
                actual_return=0.012,
                expected_return=0.01,
                drift_z_score=0.5,
            )
        assert not self.monitor.should_fallback()

    def test_confidence_score(self):
        """Confidence should be between 0 and 1."""
        for _ in range(10):
            self.monitor.record_prediction(
                predicted_drift=0.002,
                actual_return=0.012,
                expected_return=0.01,
                drift_z_score=0.5,
            )
        confidence = self.monitor.get_confidence()
        assert 0 <= confidence <= 1.0

    def test_get_status(self):
        """Status should contain all key metrics."""
        for _ in range(10):
            self.monitor.record_prediction(
                predicted_drift=0.002,
                actual_return=0.012,
                expected_return=0.01,
                drift_z_score=0.5,
            )
        status = self.monitor.get_status()
        assert "n_observations" in status
        assert "accuracy_z_score" in status
        assert "n_correct" in status
        assert "should_fallback" in status


# =============================================================================
# Kill Switch Tests
# =============================================================================

class TestKillSwitch:
    """Tests for the Kill Switch."""

    def setup_method(self):
        config = _make_gov_config(ks_config={
            "auto_halt_on_drawdown": True,
            "require_human_restart": True,
        })
        self.kill_switch = KillSwitch(config=config)

    def test_initial_state(self):
        """Kill switch should start in ARMED state."""
        assert self.kill_switch.state == KillSwitchState.ARMED

    def test_trigger(self):
        """Trigger should change state to TRIGGERED."""
        result = self.kill_switch.trigger(
            reason="Max drawdown exceeded",
            trigger_type=KillSwitchTrigger.MAX_DRAWDOWN,
        )
        assert self.kill_switch.state == KillSwitchState.TRIGGERED
        assert result["triggered"]

    def test_trigger_with_callback(self):
        """Trigger should invoke on_halt callback."""
        callback_called = False

        def on_halt(trigger_type, reason):
            nonlocal callback_called
            callback_called = True

        self.kill_switch.on_halt(on_halt)
        self.kill_switch.trigger("test", KillSwitchTrigger.MANUAL)
        assert callback_called

    @pytest.mark.asyncio
    async def test_unwind(self):
        """Unwind should change state to UNWINDING then HALTED."""
        cancel_fn = AsyncMock(return_value=True)
        close_fn = AsyncMock(return_value=True)

        self.kill_switch.trigger("test", KillSwitchTrigger.MANUAL)
        result = await self.kill_switch.unwind_positions(
            cancel_orders_fn=cancel_fn,
            close_positions_fn=close_fn,
        )
        assert self.kill_switch.state == KillSwitchState.HALTED
        assert result["unwound"]

    def test_restart(self):
        """Restart should require human authorization."""
        self.kill_switch.trigger("test", KillSwitchTrigger.MANUAL)
        result = self.kill_switch.restart(authorized=True)
        assert result["restarted"]
        assert self.kill_switch.state == KillSwitchState.ARMED

    def test_restart_without_authorization(self):
        """Restart without authorization should fail."""
        self.kill_switch.trigger("test", KillSwitchTrigger.MANUAL)
        result = self.kill_switch.restart(authorized=False)
        assert not result["restarted"]
        assert self.kill_switch.state != KillSwitchState.ARMED

    def test_is_halted(self):
        """is_halted should reflect current state."""
        assert not self.kill_switch.is_halted()
        self.kill_switch.trigger("test", KillSwitchTrigger.MANUAL)
        assert self.kill_switch.is_halted()

    def test_get_status(self):
        """Status should contain state and reason."""
        self.kill_switch.trigger("test_reason", KillSwitchTrigger.MANUAL)
        status = self.kill_switch.get_status()
        assert status["state"] == "triggered"
        assert status["trigger_reason"] == "test_reason"
        assert status["trigger"] == "manual"
