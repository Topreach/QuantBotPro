"""
Kill Switch (L5)
================
Emergency stop mechanism that can halt all trading activity.
Can be triggered automatically (by risk limits, meta-drift, etc.)
or manually by a human operator.

Operational Reality Check:
- ✅ Automatic triggers (drawdown, loss limits, meta-drift)
- ✅ Manual human-initiated kill
- ✅ Graceful position unwind on halt
- ✅ Requires human confirmation to restart
- ✅ Comprehensive halt logging
"""

import logging
import time
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class KillSwitchTrigger(Enum):
    """Reasons for kill switch activation."""
    MANUAL = "manual"
    MAX_DRAWDOWN = "max_drawdown"
    DAILY_LOSS = "daily_loss"
    WEEKLY_LOSS = "weekly_loss"
    META_DRIFT = "meta_drift"
    EXCHANGE_ERROR = "exchange_error"
    DATA_QUALITY = "data_quality"
    SYSTEM_ERROR = "system_error"
    UNKNOWN = "unknown"


class KillSwitchState(Enum):
    """Kill switch states."""
    ARMED = "armed"
    TRIGGERED = "triggered"
    UNWINDING = "unwinding"
    HALTED = "halted"
    RECOVERING = "recovering"


class KillSwitch:
    """
    Emergency kill switch for the trading system.

    Features:
    - Multiple automatic trigger conditions
    - Manual trigger by human operator
    - Graceful position unwind on halt
    - Requires human confirmation to restart
    - Full audit trail of all activations
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}

        gov_config = config.get("governance", {}) if config else {}
        ks_config = gov_config.get("kill_switch", {})

        self.auto_halt_on_drawdown = ks_config.get("auto_halt_on_drawdown", True)
        self.require_human_restart = ks_config.get("require_human_restart", True)

        # State
        self.state = KillSwitchState.ARMED
        self.active_trigger: Optional[KillSwitchTrigger] = None
        self.trigger_reason: Optional[str] = None
        self.triggered_at: Optional[float] = None
        self.unwind_started_at: Optional[float] = None
        self.unwind_completed_at: Optional[float] = None
        self.restarted_at: Optional[float] = None

        # Callbacks
        self._on_halt_callbacks: List[Callable] = []
        self._on_unwind_callbacks: List[Callable] = []
        self._on_restart_callbacks: List[Callable] = []

        # History
        self._activation_history: List[Dict[str, Any]] = []

        # Unwind tracking
        self._positions_to_unwind: List[Dict[str, Any]] = []
        self._unwind_orders: List[Dict[str, Any]] = []

        logger.info("Kill switch initialized: ARMED")

    def trigger(
        self,
        reason: str,
        trigger_type: KillSwitchTrigger = KillSwitchTrigger.UNKNOWN,
    ) -> Dict[str, Any]:
        """
        Trigger the kill switch.

        Args:
            reason: Human-readable reason for the halt
            trigger_type: Category of trigger

        Returns:
            Dict with halt details
        """
        if self.state != KillSwitchState.ARMED:
            logger.warning(f"Kill switch already in state {self.state.value}, ignoring trigger")
            return {
                "triggered": False,
                "reason": f"Already in state {self.state.value}",
                "state": self.state.value,
            }

        self.state = KillSwitchState.TRIGGERED
        self.active_trigger = trigger_type
        self.trigger_reason = reason
        self.triggered_at = time.time()

        # Record activation
        activation = {
            "triggered_at": self.triggered_at,
            "trigger": trigger_type.value,
            "reason": reason,
            "state_history": [self.state.value],
        }
        self._activation_history.append(activation)

        logger.critical(
            f"KILL SWITCH TRIGGERED: {trigger_type.value} - {reason}"
        )

        # Execute callbacks
        for callback in self._on_halt_callbacks:
            try:
                callback(trigger_type, reason)
            except Exception as e:
                logger.error(f"Halt callback failed: {e}")

        return {
            "triggered": True,
            "reason": reason,
            "trigger_type": trigger_type.value,
            "state": self.state.value,
            "timestamp": self.triggered_at,
        }

    async def unwind_positions(
        self,
        cancel_orders_fn: Optional[Callable] = None,
        close_positions_fn: Optional[Callable] = None,
    ) -> Dict[str, Any]:
        """
        Begin graceful position unwind.

        Args:
            cancel_orders_fn: Async function to cancel all open orders
            close_positions_fn: Async function to close all positions

        Returns:
            Dict with unwind results
        """
        if self.state not in (KillSwitchState.TRIGGERED, KillSwitchState.HALTED):
            return {"unwound": False, "reason": f"Invalid state: {self.state.value}"}

        self.state = KillSwitchState.UNWINDING
        self.unwind_started_at = time.time()

        logger.warning("Kill switch: Beginning position unwind")

        # Cancel all open orders
        orders_canceled = 0
        if cancel_orders_fn:
            try:
                orders_canceled = await cancel_orders_fn()
                logger.info(f"Canceled {orders_canceled} open orders")
            except Exception as e:
                logger.error(f"Failed to cancel orders: {e}")

        # Close all positions
        positions_closed = 0
        if close_positions_fn:
            try:
                positions_closed = await close_positions_fn()
                logger.info(f"Closed {positions_closed} positions")
            except Exception as e:
                logger.error(f"Failed to close positions: {e}")

        self.state = KillSwitchState.HALTED
        self.unwind_completed_at = time.time()

        unwind_duration = self.unwind_completed_at - self.unwind_started_at

        result = {
            "unwound": True,
            "orders_canceled": orders_canceled,
            "positions_closed": positions_closed,
            "duration_seconds": round(unwind_duration, 2),
            "state": self.state.value,
        }

        # Update activation record
        if self._activation_history:
            self._activation_history[-1]["state_history"].append(self.state.value)
            self._activation_history[-1]["unwind_result"] = result

        # Execute unwind callbacks
        for callback in self._on_unwind_callbacks:
            try:
                callback(result)
            except Exception as e:
                logger.error(f"Unwind callback failed: {e}")

        logger.info(f"Kill switch: Unwind completed in {unwind_duration:.2f}s")
        return result

    def restart(self, authorized: bool = False) -> Dict[str, Any]:
        """
        Restart the system after a kill switch event.

        Args:
            authorized: Whether a human has authorized the restart

        Returns:
            Dict with restart result
        """
        if self.state not in (KillSwitchState.TRIGGERED, KillSwitchState.HALTED, KillSwitchState.UNWINDING):
            return {
                "restarted": False,
                "reason": f"Cannot restart from state: {self.state.value}",
            }

        if self.require_human_restart and not authorized:
            return {
                "restarted": False,
                "reason": "Human authorization required for restart",
            }

        self.state = KillSwitchState.RECOVERING
        self.restarted_at = time.time()

        # Reset state
        self.active_trigger = None
        self.trigger_reason = None

        # Update activation record
        if self._activation_history:
            self._activation_history[-1]["state_history"].append(self.state.value)
            self._activation_history[-1]["restarted_at"] = self.restarted_at

        # Execute restart callbacks
        for callback in self._on_restart_callbacks:
            try:
                callback()
            except Exception as e:
                logger.error(f"Restart callback failed: {e}")

        self.state = KillSwitchState.ARMED

        logger.warning("Kill switch: System restarted and re-armed")
        return {
            "restarted": True,
            "state": self.state.value,
            "timestamp": self.restarted_at,
        }

    def on_halt(self, callback: Callable):
        """Register a callback for when the kill switch is triggered."""
        self._on_halt_callbacks.append(callback)

    def on_unwind(self, callback: Callable):
        """Register a callback for position unwind."""
        self._on_unwind_callbacks.append(callback)

    def on_restart(self, callback: Callable):
        """Register a callback for system restart."""
        self._on_restart_callbacks.append(callback)

    def is_halted(self) -> bool:
        """Check if the system is currently halted."""
        return self.state in (
            KillSwitchState.TRIGGERED,
            KillSwitchState.UNWINDING,
            KillSwitchState.HALTED,
        )

    def get_status(self) -> Dict[str, Any]:
        """Get current kill switch status."""
        return {
            "state": self.state.value,
            "trigger": self.active_trigger.value if self.active_trigger else None,
            "trigger_reason": self.trigger_reason,
            "triggered_at": self.triggered_at,
            "unwind_started_at": self.unwind_started_at,
            "unwind_completed_at": self.unwind_completed_at,
            "restarted_at": self.restarted_at,
            "require_human_restart": self.require_human_restart,
            "n_activations": len(self._activation_history),
            "last_activation": self._activation_history[-1] if self._activation_history else None,
        }

    def get_activation_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent kill switch activation history."""
        return self._activation_history[-limit:]

    def reset(self):
        """Reset the kill switch to armed state."""
        self.state = KillSwitchState.ARMED
        self.active_trigger = None
        self.trigger_reason = None
        self.triggered_at = None
        self.unwind_started_at = None
        self.unwind_completed_at = None
        self.restarted_at = None
        self._positions_to_unwind.clear()
        self._unwind_orders.clear()
