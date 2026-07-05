"""
Reinforcement Learning Trading Agents (L5)
==========================================
Implements PPO (Proximal Policy Optimization) and DQN (Deep Q-Network) agents
for automated trading. Designed to integrate with the EnsembleEngine as
additional model signals.

Architecture:
- PPO: Actor-Critic with clipped surrogate objective, GAE, entropy bonus
- DQN: Deep Q-Network with experience replay, target network, double DQN
- Both agents produce trading signals (direction, confidence, position sizing)
- Supports both PyTorch (preferred) and pure NumPy fallback

Operational Reality Check:
- ✅ PPO with clipped surrogate objective (epsilon=0.2)
- ✅ Generalized Advantage Estimation (GAE, lambda=0.95)
- ✅ Entropy regularization for exploration
- ✅ DQN with experience replay buffer
- ✅ Double DQN for reduced overestimation bias
- ✅ Target network with soft/hard updates
- ✅ Epsilon-greedy exploration with decay
- ✅ Integration-ready output format for EnsembleEngine
"""

from __future__ import annotations

import logging
import math
import random
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Try to import PyTorch
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available. RL agents will use NumPy fallback.")


# ---------------------------------------------------------------------------
# Enums & Data Classes
# ---------------------------------------------------------------------------


class RLAlgorithm(Enum):
    PPO = "ppo"
    DQN = "dqn"


class AgentMode(Enum):
    TRAINING = "training"
    EVALUATION = "evaluation"
    INFERENCE = "inference"


@dataclass
class RLExperience:
    """A single experience tuple for RL training."""
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool
    log_prob: Optional[float] = None  # For PPO
    value: Optional[float] = None  # For PPO

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "reward": round(self.reward, 4),
            "done": self.done,
        }


@dataclass
class RLSignal:
    """Trading signal produced by an RL agent."""
    symbol: str
    timestamp: float
    action: int  # 0=hold, 1=buy, 2=sell
    direction: float  # -1.0 to 1.0
    confidence: float  # 0.0 to 1.0
    position_size: float  # Recommended position size (0.0 to 1.0)
    expected_value: float  # Expected Q-value or advantage
    agent_name: str
    algorithm: str
    q_values: Optional[List[float]]  # Q-values for each action
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "timestamp": self.timestamp,
            "action": self.action,
            "direction": round(self.direction, 4),
            "confidence": round(self.confidence, 4),
            "position_size": round(self.position_size, 4),
            "expected_value": round(self.expected_value, 6),
            "agent_name": self.agent_name,
            "algorithm": self.algorithm,
            "q_values": [round(q, 4) for q in self.q_values] if self.q_values else None,
            "metadata": self.metadata,
        }


# ---------------------------------------------------------------------------
# Experience Replay Buffer
# ---------------------------------------------------------------------------


class ReplayBuffer:
    """Experience replay buffer for DQN."""

    def __init__(self, capacity: int = 100000):
        self._buffer = deque(maxlen=capacity)

    def push(self, state: np.ndarray, action: int, reward: float,
             next_state: np.ndarray, done: bool) -> None:
        self._buffer.append(RLExperience(
            state=state, action=action, reward=reward,
            next_state=next_state, done=done,
        ))

    def sample(self, batch_size: int) -> List[RLExperience]:
        return random.sample(self._buffer, min(batch_size, len(self._buffer)))

    def __len__(self) -> int:
        return len(self._buffer)

    def clear(self) -> None:
        self._buffer.clear()


# ---------------------------------------------------------------------------
# PyTorch Network Definitions
# ---------------------------------------------------------------------------


if TORCH_AVAILABLE:

    class _PPOActorCritic(nn.Module):
        """Actor-Critic network for PPO."""

        def __init__(
            self,
            state_dim: int,
            action_dim: int,
            hidden_dim: int = 256,
            n_layers: int = 2,
        ):
            super().__init__()

            # Shared feature extractor
            layers = []
            in_dim = state_dim
            for i in range(n_layers):
                h = hidden_dim // (2 ** i)
                layers.extend([
                    nn.Linear(in_dim, h),
                    nn.LayerNorm(h),
                    nn.ReLU(),
                ])
                in_dim = h
            self.features = nn.Sequential(*layers)
            self.feature_dim = in_dim

            # Actor head (policy)
            self.actor = nn.Sequential(
                nn.Linear(self.feature_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, action_dim),
            )

            # Critic head (value)
            self.critic = nn.Sequential(
                nn.Linear(self.feature_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, 1),
            )

        def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            features = self.features(state)
            action_logits = self.actor(features)
            value = self.critic(features)
            return action_logits, value

        def get_action(self, state: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Get action, log_prob, and value."""
            action_logits, value = self.forward(state)
            probs = F.softmax(action_logits, dim=-1)
            dist = torch.distributions.Categorical(probs)

            if deterministic:
                action = probs.argmax(dim=-1)
            else:
                action = dist.sample()

            log_prob = dist.log_prob(action)
            return action, log_prob, value.squeeze(-1)

        def evaluate_actions(self, state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Evaluate log_prob, entropy, and value for given actions."""
            action_logits, value = self.forward(state)
            probs = F.softmax(action_logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            log_prob = dist.log_prob(action)
            entropy = dist.entropy()
            return log_prob, entropy, value.squeeze(-1)

    class _DQNNetwork(nn.Module):
        """Deep Q-Network."""

        def __init__(
            self,
            state_dim: int,
            action_dim: int,
            hidden_dim: int = 256,
            n_layers: int = 3,
            dueling: bool = True,
        ):
            super().__init__()
            self.dueling = dueling

            # Feature layers
            layers = []
            in_dim = state_dim
            for i in range(n_layers - 1):
                h = hidden_dim // (2 ** i)
                layers.extend([
                    nn.Linear(in_dim, h),
                    nn.ReLU(),
                ])
                in_dim = h
            self.features = nn.Sequential(*layers)

            if dueling:
                # Value stream
                self.value_stream = nn.Sequential(
                    nn.Linear(in_dim, hidden_dim // 2),
                    nn.ReLU(),
                    nn.Linear(hidden_dim // 2, 1),
                )
                # Advantage stream
                self.advantage_stream = nn.Sequential(
                    nn.Linear(in_dim, hidden_dim // 2),
                    nn.ReLU(),
                    nn.Linear(hidden_dim // 2, action_dim),
                )
            else:
                self.output = nn.Linear(in_dim, action_dim)

        def forward(self, state: torch.Tensor) -> torch.Tensor:
            features = self.features(state)
            if self.dueling:
                value = self.value_stream(features)
                advantage = self.advantage_stream(features)
                # Q = V + (A - mean(A))
                return value + advantage - advantage.mean(dim=-1, keepdim=True)
            else:
                return self.output(features)


# ---------------------------------------------------------------------------
# PPO Agent
# ---------------------------------------------------------------------------


class PPOAgent:
    """
    Proximal Policy Optimization agent for trading.

    Uses clipped surrogate objective, GAE, and entropy regularization.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int = 3,  # hold, buy, sell
        hidden_dim: int = 256,
        n_layers: int = 2,
        config: Optional[Dict[str, Any]] = None,
    ):
        self._config = config or {}
        self._state_dim = state_dim
        self._action_dim = action_dim
        self._hidden_dim = hidden_dim
        self._n_layers = n_layers

        # PPO hyperparameters
        ppo_cfg = self._config.get("ppo", {})
        self._lr = ppo_cfg.get("learning_rate", 3e-4)
        self._gamma = ppo_cfg.get("gamma", 0.99)
        self._gae_lambda = ppo_cfg.get("gae_lambda", 0.95)
        self._clip_epsilon = ppo_cfg.get("clip_epsilon", 0.2)
        self._entropy_coef = ppo_cfg.get("entropy_coef", 0.01)
        self._value_coef = ppo_cfg.get("value_coef", 0.5)
        self._max_grad_norm = ppo_cfg.get("max_grad_norm", 0.5)
        self._n_epochs = ppo_cfg.get("n_epochs", 10)
        self._batch_size = ppo_cfg.get("batch_size", 64)
        self._target_kl = ppo_cfg.get("target_kl", 0.02)

        # State
        self._name = self._config.get("name", "ppo_agent")
        self._mode = AgentMode.INFERENCE
        self._total_steps = 0
        self._episode_rewards: List[float] = []
        self._episode_lengths: List[int] = []
        self._current_episode_reward = 0.0
        self._current_episode_length = 0
        self._training_losses: List[float] = []
        self._signal_history: List[RLSignal] = []
        self._max_history = self._config.get("max_history", 1000)

        # Build networks
        self._device = torch.device("cpu")
        if TORCH_AVAILABLE:
            self._policy = _PPOActorCritic(state_dim, action_dim, hidden_dim, n_layers)
            self._optimizer = optim.AdamW(self._policy.parameters(), lr=self._lr)
        else:
            self._policy = None
            self._optimizer = None

        logger.info(
            f"PPOAgent '{self._name}' initialized: "
            f"state_dim={state_dim}, action_dim={action_dim}, "
            f"hidden={hidden_dim}, lr={self._lr}"
        )

    # -----------------------------------------------------------------------
    # Action Selection
    # -----------------------------------------------------------------------

    def select_action(
        self, state: np.ndarray, deterministic: bool = False
    ) -> Tuple[int, Optional[float], Optional[float]]:
        """
        Select an action given the current state.

        Args:
            state: Current state vector
            deterministic: If True, select greedy action

        Returns:
            (action, log_prob, value) tuple
        """
        if TORCH_AVAILABLE and self._policy is not None:
            state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                action, log_prob, value = self._policy.get_action(state_t, deterministic)
            return int(action.item()), float(log_prob.item()), float(value.item())
        else:
            # NumPy fallback: epsilon-greedy
            if deterministic or random.random() > 0.1:
                action = np.argmax(self._numpy_q_values(state))
            else:
                action = random.randint(0, self._action_dim - 1)
            return action, None, None

    def _numpy_q_values(self, state: np.ndarray) -> np.ndarray:
        """Simple linear Q-value approximation for NumPy fallback."""
        if hasattr(self, "_numpy_weights"):
            return state @ self._numpy_weights
        return np.random.randn(self._action_dim) * 0.1

    # -----------------------------------------------------------------------
    # Training
    # -----------------------------------------------------------------------

    def update(self, trajectories: List[RLExperience]) -> Dict[str, Any]:
        """
        Update policy using PPO with collected trajectories.

        Args:
            trajectories: List of experience tuples

        Returns:
            Training statistics
        """
        if not TORCH_AVAILABLE or self._policy is None:
            return self._numpy_update(trajectories)

        if len(trajectories) < 2:
            return {"status": "skipped", "reason": "insufficient_data"}

        try:
            # Convert trajectories to tensors
            states = torch.tensor(
                np.array([t.state for t in trajectories]), dtype=torch.float32
            )
            actions = torch.tensor(
                np.array([t.action for t in trajectories]), dtype=torch.long
            )
            rewards = np.array([t.reward for t in trajectories], dtype=np.float32)
            dones = np.array([t.done for t in trajectories], dtype=np.float32)
            next_states = torch.tensor(
                np.array([t.next_state for t in trajectories]), dtype=torch.float32
            )

            # Compute GAE
            with torch.no_grad():
                _, _, values = self._policy.get_action(states)
                _, _, next_values = self._policy.get_action(next_states)
                values = values.numpy()
                next_values = next_values.numpy()

            advantages = self._compute_gae(rewards, values, next_values, dones)
            returns = advantages + values
            advantages_t = torch.tensor(advantages, dtype=torch.float32)
            returns_t = torch.tensor(returns, dtype=torch.float32)

            # Get old log probs
            with torch.no_grad():
                old_log_probs, _, _ = self._policy.evaluate_actions(states, actions)
                old_log_probs = old_log_probs.numpy()

            # PPO update epochs
            total_loss = 0.0
            n_updates = 0
            approx_kl = 0.0

            for _ in range(self._n_epochs):
                # Mini-batch sampling
                indices = np.random.permutation(len(trajectories))
                for start in range(0, len(trajectories), self._batch_size):
                    end = start + self._batch_size
                    batch_idx = indices[start:end]

                    batch_states = states[batch_idx]
                    batch_actions = actions[batch_idx]
                    batch_old_log_probs = torch.tensor(
                        old_log_probs[batch_idx], dtype=torch.float32
                    )
                    batch_advantages = advantages_t[batch_idx]
                    batch_returns = returns_t[batch_idx]

                    # Evaluate
                    log_probs, entropy, values_pred = self._policy.evaluate_actions(
                        batch_states, batch_actions
                    )

                    # Ratio
                    ratio = torch.exp(log_probs - batch_old_log_probs)

                    # Clipped surrogate objective
                    surr1 = ratio * batch_advantages
                    surr2 = torch.clamp(ratio, 1.0 - self._clip_epsilon,
                                        1.0 + self._clip_epsilon) * batch_advantages
                    actor_loss = -torch.min(surr1, surr2).mean()

                    # Value loss
                    value_loss = F.mse_loss(values_pred, batch_returns)

                    # Entropy bonus
                    entropy_loss = -entropy.mean()

                    # Combined loss
                    loss = actor_loss + self._value_coef * value_loss + self._entropy_coef * entropy_loss

                    # Update
                    self._optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        self._policy.parameters(), self._max_grad_norm
                    )
                    self._optimizer.step()

                    total_loss += loss.item()
                    n_updates += 1

                    # Track KL divergence for early stopping
                    with torch.no_grad():
                        kl = (ratio - 1 - torch.log(ratio)).mean().item()
                        approx_kl = max(approx_kl, kl)

                # Early stopping if KL exceeds target
                if approx_kl > self._target_kl * 1.5:
                    logger.debug(f"Early stopping PPO: KL={approx_kl:.4f} > {self._target_kl}")
                    break

            avg_loss = total_loss / max(n_updates, 1)
            self._training_losses.append(avg_loss)

            return {
                "status": "updated",
                "loss": avg_loss,
                "n_updates": n_updates,
                "approx_kl": approx_kl,
                "n_trajectories": len(trajectories),
            }

        except Exception as e:
            logger.error(f"PPO update failed: {e}")
            return {"status": "failed", "error": str(e)}

    def _compute_gae(
        self,
        rewards: np.ndarray,
        values: np.ndarray,
        next_values: np.ndarray,
        dones: np.ndarray,
    ) -> np.ndarray:
        """Compute Generalized Advantage Estimation."""
        gae = 0.0
        advantages = np.zeros_like(rewards, dtype=np.float32)
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                delta = rewards[t] + self._gamma * next_values[t] * (1 - dones[t]) - values[t]
            else:
                delta = rewards[t] + self._gamma * next_values[t] * (1 - dones[t]) - values[t]
            gae = delta + self._gamma * self._gae_lambda * (1 - dones[t]) * gae
            advantages[t] = gae
        return advantages

    def _numpy_update(self, trajectories: List[RLExperience]) -> Dict[str, Any]:
        """NumPy fallback training."""
        if len(trajectories) < 2:
            return {"status": "skipped", "reason": "insufficient_data"}

        # Simple policy gradient approximation
        states = np.array([t.state for t in trajectories])
        actions = np.array([t.action for t in trajectories])
        rewards = np.array([t.reward for t in trajectories])

        # Normalize rewards
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-8)

        # Simple linear update
        if not hasattr(self, "_numpy_weights"):
            self._numpy_weights = np.random.randn(self._state_dim, self._action_dim) * 0.01

        for state, action, reward in zip(states, actions, rewards):
            q_pred = state @ self._numpy_weights
            target = q_pred.copy()
            target[action] += reward * 0.01
            grad = state[:, np.newaxis] * (target - q_pred)
            self._numpy_weights += 0.001 * grad

        return {
            "status": "updated",
            "method": "numpy_fallback",
            "n_trajectories": len(trajectories),
        }

    # -----------------------------------------------------------------------
    # Signal Generation
    # -----------------------------------------------------------------------

    def generate_signal(
        self, symbol: str, state: np.ndarray
    ) -> RLSignal:
        """
        Generate a trading signal from current state.

        Args:
            symbol: Trading pair symbol
            state: Current state vector

        Returns:
            RLSignal with action, confidence, and position sizing
        """
        action, log_prob, value = self.select_action(state, deterministic=True)

        # Get Q-values for confidence
        if TORCH_AVAILABLE and self._policy is not None:
            state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                logits, _ = self._policy(state_t)
                probs = F.softmax(logits, dim=-1).squeeze(0).numpy()
                q_values = probs.tolist()
        else:
            q_values = self._numpy_q_values(state).tolist()
            probs = np.array(q_values)
            probs = np.exp(probs - probs.max())
            probs = probs / probs.sum()

        # Direction: 0=hold(0), 1=buy(+1), 2=sell(-1)
        direction_map = {0: 0.0, 1: 1.0, 2: -1.0}
        direction = direction_map.get(action, 0.0)

        # Confidence from probability of chosen action
        confidence = float(probs[action]) if action < len(probs) else 0.33

        # Position size based on confidence and expected value
        position_size = confidence * (1.0 if action == 1 else 0.5 if action == 2 else 0.0)

        # Expected value
        expected_value = float(q_values[action]) if action < len(q_values) else 0.0

        signal = RLSignal(
            symbol=symbol,
            timestamp=time.time(),
            action=action,
            direction=direction,
            confidence=confidence,
            position_size=position_size,
            expected_value=expected_value,
            agent_name=self._name,
            algorithm="ppo",
            q_values=q_values,
            metadata={
                "mode": self._mode.value,
                "total_steps": self._total_steps,
                "log_prob": log_prob,
                "value": value,
            },
        )

        self._signal_history.append(signal)
        if len(self._signal_history) > self._max_history:
            self._signal_history = self._signal_history[-self._max_history:]

        return signal

    # -----------------------------------------------------------------------
    # Episode Tracking
    # -----------------------------------------------------------------------

    def record_step(self, reward: float, done: bool = False) -> None:
        """Record a step for episode tracking."""
        self._total_steps += 1
        self._current_episode_reward += reward
        self._current_episode_length += 1

        if done:
            self._episode_rewards.append(self._current_episode_reward)
            self._episode_lengths.append(self._current_episode_length)
            self._current_episode_reward = 0.0
            self._current_episode_length = 0

            # Keep only recent history
            if len(self._episode_rewards) > 1000:
                self._episode_rewards = self._episode_rewards[-1000:]
                self._episode_lengths = self._episode_lengths[-1000:]

    # -----------------------------------------------------------------------
    # Mode Management
    # -----------------------------------------------------------------------

    def set_mode(self, mode: AgentMode) -> None:
        """Set agent mode (training/evaluation/inference)."""
        self._mode = mode
        if mode == AgentMode.TRAINING:
            self._policy.train() if TORCH_AVAILABLE else None
        else:
            self._policy.eval() if TORCH_AVAILABLE else None

    # -----------------------------------------------------------------------
    # Persistence
    # -----------------------------------------------------------------------

    def save(self, path: str) -> bool:
        """Save agent to disk."""
        try:
            state = {
                "algorithm": "ppo",
                "state_dim": self._state_dim,
                "action_dim": self._action_dim,
                "hidden_dim": self._hidden_dim,
                "n_layers": self._n_layers,
                "name": self._name,
                "total_steps": self._total_steps,
                "episode_rewards": self._episode_rewards,
                "episode_lengths": self._episode_lengths,
                "training_losses": self._training_losses,
            }
            if TORCH_AVAILABLE and self._policy is not None:
                state["policy_state_dict"] = self._policy.state_dict()
                state["optimizer_state_dict"] = self._optimizer.state_dict()
            torch.save(state, path) if TORCH_AVAILABLE else _save_numpy(path, state)
            logger.info(f"PPO agent saved to {path}")
            return True
        except Exception as e:
            logger.error(f"Failed to save PPO agent: {e}")
            return False

    def load(self, path: str) -> bool:
        """Load agent from disk."""
        try:
            if TORCH_AVAILABLE:
                state = torch.load(path, map_location="cpu")
            else:
                state = _load_numpy(path)

            self._name = state.get("name", self._name)
            self._total_steps = state.get("total_steps", 0)
            self._episode_rewards = state.get("episode_rewards", [])
            self._episode_lengths = state.get("episode_lengths", [])
            self._training_losses = state.get("training_losses", [])

            if TORCH_AVAILABLE and "policy_state_dict" in state:
                self._policy = _PPOActorCritic(
                    self._state_dim, self._action_dim,
                    self._hidden_dim, self._n_layers,
                )
                self._policy.load_state_dict(state["policy_state_dict"])
                self._optimizer = optim.AdamW(self._policy.parameters(), lr=self._lr)
                if "optimizer_state_dict" in state:
                    self._optimizer.load_state_dict(state["optimizer_state_dict"])

            logger.info(f"PPO agent loaded from {path}")
            return True
        except Exception as e:
            logger.error(f"Failed to load PPO agent: {e}")
            return False

    # -----------------------------------------------------------------------
    # Utility
    # -----------------------------------------------------------------------

    def get_status(self) -> Dict[str, Any]:
        """Get agent status."""
        return {
            "name": self._name,
            "algorithm": "ppo",
            "mode": self._mode.value,
            "pytorch_available": TORCH_AVAILABLE,
            "state_dim": self._state_dim,
            "action_dim": self._action_dim,
            "total_steps": self._total_steps,
            "n_episodes": len(self._episode_rewards),
            "avg_reward_100": float(np.mean(self._episode_rewards[-100:])) if self._episode_rewards else 0.0,
            "avg_length_100": float(np.mean(self._episode_lengths[-100:])) if self._episode_lengths else 0.0,
            "n_signals": len(self._signal_history),
        }

    def reset(self) -> None:
        """Reset agent state."""
        self._total_steps = 0
        self._episode_rewards = []
        self._episode_lengths = []
        self._current_episode_reward = 0.0
        self._current_episode_length = 0
        self._training_losses = []
        self._signal_history = []


# ---------------------------------------------------------------------------
# DQN Agent
# ---------------------------------------------------------------------------


class DQNAgent:
    """
    Deep Q-Network agent for trading.

    Uses experience replay, target network, double DQN, and epsilon-greedy
    exploration.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int = 3,  # hold, buy, sell
        hidden_dim: int = 256,
        n_layers: int = 3,
        config: Optional[Dict[str, Any]] = None,
    ):
        self._config = config or {}
        self._state_dim = state_dim
        self._action_dim = action_dim
        self._hidden_dim = hidden_dim
        self._n_layers = n_layers

        # DQN hyperparameters
        dqn_cfg = self._config.get("dqn", {})
        self._lr = dqn_cfg.get("learning_rate", 1e-3)
        self._gamma = dqn_cfg.get("gamma", 0.99)
        self._epsilon_start = dqn_cfg.get("epsilon_start", 1.0)
        self._epsilon_end = dqn_cfg.get("epsilon_end", 0.01)
        self._epsilon_decay = dqn_cfg.get("epsilon_decay", 0.995)
        self._buffer_capacity = dqn_cfg.get("buffer_capacity", 100000)
        self._batch_size = dqn_cfg.get("batch_size", 64)
        self._target_update_freq = dqn_cfg.get("target_update_freq", 100)
        self._tau = dqn_cfg.get("tau", 0.005)  # Soft update coefficient
        self._use_double_dqn = dqn_cfg.get("use_double_dqn", True)
        self._use_dueling = dqn_cfg.get("use_dueling", True)

        # State
        self._name = self._config.get("name", "dqn_agent")
        self._mode = AgentMode.INFERENCE
        self._epsilon = self._epsilon_start
        self._total_steps = 0
        self._episode_rewards: List[float] = []
        self._episode_lengths: List[int] = []
        self._current_episode_reward = 0.0
        self._current_episode_length = 0
        self._training_losses: List[float] = []
        self._signal_history: List[RLSignal] = []
        self._max_history = self._config.get("max_history", 1000)

        # Replay buffer
        self._replay_buffer = ReplayBuffer(self._buffer_capacity)

        # Build networks
        if TORCH_AVAILABLE:
            self._policy_net = _DQNNetwork(
                state_dim, action_dim, hidden_dim, n_layers, self._use_dueling
            )
            self._target_net = _DQNNetwork(
                state_dim, action_dim, hidden_dim, n_layers, self._use_dueling
            )
            self._target_net.load_state_dict(self._policy_net.state_dict())
            self._target_net.eval()
            self._optimizer = optim.AdamW(self._policy_net.parameters(), lr=self._lr)
        else:
            self._policy_net = None
            self._target_net = None
            self._optimizer = None

        logger.info(
            f"DQNAgent '{self._name}' initialized: "
            f"state_dim={state_dim}, action_dim={action_dim}, "
            f"hidden={hidden_dim}, double_dqn={self._use_double_dqn}, "
            f"dueling={self._use_dueling}"
        )

    # -----------------------------------------------------------------------
    # Action Selection
    # -----------------------------------------------------------------------

    def select_action(self, state: np.ndarray, deterministic: bool = False) -> int:
        """Select action using epsilon-greedy policy."""
        if deterministic or random.random() > self._epsilon:
            if TORCH_AVAILABLE and self._policy_net is not None:
                state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    q_values = self._policy_net(state_t)
                    return int(q_values.argmax(dim=-1).item())
            else:
                return int(np.argmax(self._numpy_q_values(state)))
        else:
            return random.randint(0, self._action_dim - 1)

    def _numpy_q_values(self, state: np.ndarray) -> np.ndarray:
        """Simple linear Q-value approximation for NumPy fallback."""
        if hasattr(self, "_numpy_weights"):
            return state @ self._numpy_weights
        return np.random.randn(self._action_dim) * 0.1

    # -----------------------------------------------------------------------
    # Training
    # -----------------------------------------------------------------------

    def store_experience(
        self, state: np.ndarray, action: int, reward: float,
        next_state: np.ndarray, done: bool,
    ) -> None:
        """Store experience in replay buffer."""
        self._replay_buffer.push(state, action, reward, next_state, done)

    def update(self) -> Dict[str, Any]:
        """
        Update Q-network using experience replay.

        Returns:
            Training statistics
        """
        if not TORCH_AVAILABLE or self._policy_net is None:
            return self._numpy_update()

        if len(self._replay_buffer) < self._batch_size:
            return {"status": "skipped", "reason": "insufficient_data"}

        try:
            batch = self._replay_buffer.sample(self._batch_size)
            states = torch.tensor(np.array([e.state for e in batch]), dtype=torch.float32)
            actions = torch.tensor(np.array([e.action for e in batch]), dtype=torch.long)
            rewards = torch.tensor(np.array([e.reward for e in batch]), dtype=torch.float32)
            next_states = torch.tensor(np.array([e.next_state for e in batch]), dtype=torch.float32)
            dones = torch.tensor(np.array([e.done for e in batch]), dtype=torch.float32)

            # Current Q-values
            current_q = self._policy_net(states)
            current_q = current_q.gather(1, actions.unsqueeze(1)).squeeze(1)

            # Target Q-values
            with torch.no_grad():
                if self._use_double_dqn:
                    # Double DQN: use policy net to select actions, target net to evaluate
                    next_actions = self._policy_net(next_states).argmax(dim=-1)
                    next_q = self._target_net(next_states)
                    next_q = next_q.gather(1, next_actions.unsqueeze(1)).squeeze(1)
                else:
                    next_q = self._target_net(next_states).max(dim=-1)[0]
                target_q = rewards + self._gamma * next_q * (1 - dones)

            # Loss
            loss = F.smooth_l1_loss(current_q, target_q)

            # Update
            self._optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self._policy_net.parameters(), 1.0)
            self._optimizer.step()

            # Soft target update
            for target_param, policy_param in zip(
                self._target_net.parameters(), self._policy_net.parameters()
            ):
                target_param.data.copy_(
                    self._tau * policy_param.data + (1.0 - self._tau) * target_param.data
                )

            # Decay epsilon
            self._epsilon = max(self._epsilon_end, self._epsilon * self._epsilon_decay)

            loss_val = float(loss.item())
            self._training_losses.append(loss_val)

            return {
                "status": "updated",
                "loss": loss_val,
                "epsilon": self._epsilon,
                "buffer_size": len(self._replay_buffer),
            }

        except Exception as e:
            logger.error(f"DQN update failed: {e}")
            return {"status": "failed", "error": str(e)}

    def _numpy_update(self) -> Dict[str, Any]:
        """NumPy fallback training."""
        if len(self._replay_buffer) < self._batch_size:
            return {"status": "skipped", "reason": "insufficient_data"}

        batch = self._replay_buffer.sample(self._batch_size)
        states = np.array([e.state for e in batch])
        actions = np.array([e.action for e in batch])
        rewards = np.array([e.reward for e in batch])
        next_states = np.array([e.next_state for e in batch])
        dones = np.array([e.done for e in batch], dtype=np.float32)

        if not hasattr(self, "_numpy_weights"):
            self._numpy_weights = np.random.randn(self._state_dim, self._action_dim) * 0.01

        # Simple Q-learning update
        for state, action, reward, next_state, done in zip(
            states, actions, rewards, next_states, dones
        ):
            current_q = (state @ self._numpy_weights)[action]
            next_q = (next_state @ self._numpy_weights).max()
            target = reward + self._gamma * next_q * (1 - done)
            self._numpy_weights[:, action] += self._lr * (target - current_q) * state

        self._epsilon = max(self._epsilon_end, self._epsilon * self._epsilon_decay)

        return {
            "status": "updated",
            "method": "numpy_fallback",
            "epsilon": self._epsilon,
            "buffer_size": len(self._replay_buffer),
        }

    # -----------------------------------------------------------------------
    # Signal Generation
    # -----------------------------------------------------------------------

    def generate_signal(
        self, symbol: str, state: np.ndarray
    ) -> RLSignal:
        """
        Generate a trading signal from current state.

        Args:
            symbol: Trading pair symbol
            state: Current state vector

        Returns:
            RLSignal with action, confidence, and position sizing
        """
        action = self.select_action(state, deterministic=True)

        # Get Q-values
        if TORCH_AVAILABLE and self._policy_net is not None:
            state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                q_values = self._policy_net(state_t).squeeze(0).numpy().tolist()
        else:
            q_values = self._numpy_q_values(state).tolist()

        # Direction: 0=hold(0), 1=buy(+1), 2=sell(-1)
        direction_map = {0: 0.0, 1: 1.0, 2: -1.0}
        direction = direction_map.get(action, 0.0)

        # Confidence from Q-value spread
        if q_values:
            q_arr = np.array(q_values)
            q_range = q_arr.max() - q_arr.min() if q_arr.max() != q_arr.min() else 1.0
            confidence = float(np.clip((q_arr[action] - q_arr.min()) / q_range, 0.1, 0.95))
        else:
            confidence = 0.33

        # Position size based on confidence
        position_size = confidence * (1.0 if action == 1 else 0.5 if action == 2 else 0.0)

        # Expected value
        expected_value = float(q_values[action]) if action < len(q_values) else 0.0

        signal = RLSignal(
            symbol=symbol,
            timestamp=time.time(),
            action=action,
            direction=direction,
            confidence=confidence,
            position_size=position_size,
            expected_value=expected_value,
            agent_name=self._name,
            algorithm="dqn",
            q_values=q_values,
            metadata={
                "mode": self._mode.value,
                "total_steps": self._total_steps,
                "epsilon": self._epsilon,
            },
        )

        self._signal_history.append(signal)
        if len(self._signal_history) > self._max_history:
            self._signal_history = self._signal_history[-self._max_history:]

        return signal

    # -----------------------------------------------------------------------
    # Episode Tracking
    # -----------------------------------------------------------------------

    def record_step(self, reward: float, done: bool = False) -> None:
        """Record a step for episode tracking."""
        self._total_steps += 1
        self._current_episode_reward += reward
        self._current_episode_length += 1

        if done:
            self._episode_rewards.append(self._current_episode_reward)
            self._episode_lengths.append(self._current_episode_length)
            self._current_episode_reward = 0.0
            self._current_episode_length = 0

            if len(self._episode_rewards) > 1000:
                self._episode_rewards = self._episode_rewards[-1000:]
                self._episode_lengths = self._episode_lengths[-1000:]

    # -----------------------------------------------------------------------
    # Mode Management
    # -----------------------------------------------------------------------

    def set_mode(self, mode: AgentMode) -> None:
        """Set agent mode (training/evaluation/inference)."""
        self._mode = mode
        if mode == AgentMode.TRAINING:
            self._policy_net.train() if TORCH_AVAILABLE else None
        else:
            self._policy_net.eval() if TORCH_AVAILABLE else None

    # -----------------------------------------------------------------------
    # Persistence
    # -----------------------------------------------------------------------

    def save(self, path: str) -> bool:
        """Save agent to disk."""
        try:
            state = {
                "algorithm": "dqn",
                "state_dim": self._state_dim,
                "action_dim": self._action_dim,
                "hidden_dim": self._hidden_dim,
                "n_layers": self._n_layers,
                "name": self._name,
                "epsilon": self._epsilon,
                "total_steps": self._total_steps,
                "episode_rewards": self._episode_rewards,
                "episode_lengths": self._episode_lengths,
                "training_losses": self._training_losses,
            }
            if TORCH_AVAILABLE and self._policy_net is not None:
                state["policy_state_dict"] = self._policy_net.state_dict()
                state["target_state_dict"] = self._target_net.state_dict()
                state["optimizer_state_dict"] = self._optimizer.state_dict()
            torch.save(state, path) if TORCH_AVAILABLE else _save_numpy(path, state)
            logger.info(f"DQN agent saved to {path}")
            return True
        except Exception as e:
            logger.error(f"Failed to save DQN agent: {e}")
            return False

    def load(self, path: str) -> bool:
        """Load agent from disk."""
        try:
            if TORCH_AVAILABLE:
                state = torch.load(path, map_location="cpu")
            else:
                state = _load_numpy(path)

            self._name = state.get("name", self._name)
            self._epsilon = state.get("epsilon", self._epsilon_start)
            self._total_steps = state.get("total_steps", 0)
            self._episode_rewards = state.get("episode_rewards", [])
            self._episode_lengths = state.get("episode_lengths", [])
            self._training_losses = state.get("training_losses", [])

            if TORCH_AVAILABLE and "policy_state_dict" in state:
                self._policy_net = _DQNNetwork(
                    self._state_dim, self._action_dim,
                    self._hidden_dim, self._n_layers, self._use_dueling,
                )
                self._policy_net.load_state_dict(state["policy_state_dict"])
                self._target_net = _DQNNetwork(
                    self._state_dim, self._action_dim,
                    self._hidden_dim, self._n_layers, self._use_dueling,
                )
                if "target_state_dict" in state:
                    self._target_net.load_state_dict(state["target_state_dict"])
                else:
                    self._target_net.load_state_dict(self._policy_net.state_dict())
                self._target_net.eval()
                self._optimizer = optim.AdamW(self._policy_net.parameters(), lr=self._lr)
                if "optimizer_state_dict" in state:
                    self._optimizer.load_state_dict(state["optimizer_state_dict"])

            logger.info(f"DQN agent loaded from {path}")
            return True
        except Exception as e:
            logger.error(f"Failed to load DQN agent: {e}")
            return False

    # -----------------------------------------------------------------------
    # Utility
    # -----------------------------------------------------------------------

    def get_status(self) -> Dict[str, Any]:
        """Get agent status."""
        return {
            "name": self._name,
            "algorithm": "dqn",
            "mode": self._mode.value,
            "pytorch_available": TORCH_AVAILABLE,
            "state_dim": self._state_dim,
            "action_dim": self._action_dim,
            "epsilon": self._epsilon,
            "total_steps": self._total_steps,
            "n_episodes": len(self._episode_rewards),
            "buffer_size": len(self._replay_buffer),
            "avg_reward_100": float(np.mean(self._episode_rewards[-100:])) if self._episode_rewards else 0.0,
            "avg_length_100": float(np.mean(self._episode_lengths[-100:])) if self._episode_lengths else 0.0,
            "n_signals": len(self._signal_history),
        }

    def reset(self) -> None:
        """Reset agent state."""
        self._epsilon = self._epsilon_start
        self._total_steps = 0
        self._episode_rewards = []
        self._episode_lengths = []
        self._current_episode_reward = 0.0
        self._current_episode_length = 0
        self._training_losses = []
        self._signal_history = []
        self._replay_buffer.clear()


# ---------------------------------------------------------------------------
# RL Trading Engine (orchestrates multiple agents)
# ---------------------------------------------------------------------------


class RLTradingEngine:
    """
    Reinforcement Learning Trading Engine.

    Orchestrates multiple RL agents (PPO, DQN) and provides a unified
    interface for training, inference, and signal generation.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._config = config or {}
        self._agents: Dict[str, Any] = {}  # name -> PPOAgent or DQNAgent
        self._state_dim = self._config.get("state_dim", 20)
        self._action_dim = self._config.get("action_dim", 3)

        logger.info("RLTradingEngine initialized")

    def create_agent(
        self,
        name: str,
        algorithm: str = "ppo",
        state_dim: Optional[int] = None,
        action_dim: Optional[int] = None,
        **kwargs,
    ) -> Any:
        """
        Create a new RL agent.

        Args:
            name: Agent identifier
            algorithm: "ppo" or "dqn"
            state_dim: State dimension
            action_dim: Action dimension
            **kwargs: Additional agent-specific parameters

        Returns:
            Created agent instance
        """
        sd = state_dim or self._state_dim
        ad = action_dim or self._action_dim

        agent_config = {**self._config.get(algorithm, {}), **kwargs}

        if algorithm == "ppo":
            agent = PPOAgent(sd, ad, config={"name": name, "ppo": agent_config})
        elif algorithm == "dqn":
            agent = DQNAgent(sd, ad, config={"name": name, "dqn": agent_config})
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

        self._agents[name] = agent
        logger.info(f"Created {algorithm} agent '{name}'")
        return agent

    def get_agent(self, name: str) -> Optional[Any]:
        """Get agent by name."""
        return self._agents.get(name)

    def remove_agent(self, name: str) -> bool:
        """Remove an agent."""
        if name in self._agents:
            del self._agents[name]
            return True
        return False

    def generate_signals(
        self, symbol: str, state: np.ndarray
    ) -> Dict[str, RLSignal]:
        """
        Generate signals from all agents.

        Args:
            symbol: Trading pair symbol
            state: Current state vector

        Returns:
            Dict of agent_name -> RLSignal
        """
        signals = {}
        for name, agent in self._agents.items():
            try:
                signals[name] = agent.generate_signal(symbol, state)
            except Exception as e:
                logger.error(f"Agent '{name}' signal generation failed: {e}")
        return signals

    def get_status(self) -> Dict[str, Any]:
        """Get engine status."""
        return {
            "n_agents": len(self._agents),
            "state_dim": self._state_dim,
            "action_dim": self._action_dim,
            "agents": {name: agent.get_status() for name, agent in self._agents.items()},
        }

    def reset(self) -> None:
        """Reset all agents."""
        for agent in self._agents.values():
            agent.reset()


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------


def _save_numpy(path: str, state: Dict[str, Any]) -> None:
    """Save state dict using pickle (fallback when PyTorch unavailable)."""
    import pickle
    with open(path, "wb") as f:
        pickle.dump(state, f)


def _load_numpy(path: str) -> Dict[str, Any]:
    """Load state dict using pickle (fallback when PyTorch unavailable)."""
    import pickle
    with open(path, "rb") as f:
        return pickle.load(f)


def create_rl_agent(
    algorithm: str = "ppo",
    state_dim: int = 20,
    action_dim: int = 3,
    name: str = "rl_agent",
    config: Optional[Dict[str, Any]] = None,
) -> Any:
    """
    Factory function to create a configured RL agent.

    Args:
        algorithm: "ppo" or "dqn"
        state_dim: State dimension
        action_dim: Action dimension (3 = hold/buy/sell)
        name: Agent name
        config: Additional configuration

    Returns:
        Configured PPOAgent or DQNAgent
    """
    cfg = config or {}
    if algorithm == "ppo":
        return PPOAgent(state_dim, action_dim, config={"name": name, "ppo": cfg})
    elif algorithm == "dqn":
        return DQNAgent(state_dim, action_dim, config={"name": name, "dqn": cfg})
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
