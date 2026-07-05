"""
API Configuration
=================
Loads API-specific settings from environment variables (.env).

All configuration is environment-driven for industrial deployment.
No hardcoded secrets or defaults for sensitive values.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from utils.config_loader import ConfigLoader

# Load .env file from project root as early as possible so all
# os.getenv() calls below see the values.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DOTENV_PATH = _PROJECT_ROOT / ".env"
if _DOTENV_PATH.exists():
    load_dotenv(dotenv_path=str(_DOTENV_PATH))
else:
    # Also try current working directory
    load_dotenv()


class ConfigError(Exception):
    """Raised when required configuration is missing or invalid."""
    pass


def _require_env(name: str, default: Optional[str] = None) -> str:
    """Read a required environment variable or raise ConfigError."""
    value = os.getenv(name, default)
    if value is None or value.strip() == "":
        raise ConfigError(
            f"Required environment variable '{name}' is not set. "
            f"Check your .env file."
        )
    return value.strip()


def _env_bool(name: str, default: bool = False) -> bool:
    """Read a boolean environment variable."""
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in ("true", "1", "yes", "on")


def _env_int(name: str, default: int) -> int:
    """Read an integer environment variable."""
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    try:
        return int(value.strip())
    except ValueError:
        raise ConfigError(f"Environment variable '{name}' must be an integer, got '{value}'")


def _env_float(name: str, default: float) -> float:
    """Read a float environment variable."""
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    try:
        return float(value.strip())
    except ValueError:
        raise ConfigError(f"Environment variable '{name}' must be a float, got '{value}'")


class APIConfig:
    """API configuration loaded from environment variables."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        # Load YAML config as fallback/base
        if config is None:
            loader = ConfigLoader()
            config = loader.load() if loader._config is None else loader._config

        api_yaml = config.get("api", {})

        # ── Server ──────────────────────────────────────────────
        self.host: str = os.getenv("API_HOST", api_yaml.get("host", "0.0.0.0"))
        self.port: int = _env_int("API_PORT", api_yaml.get("port", 8000))
        self.debug: bool = _env_bool("API_DEBUG", api_yaml.get("debug", False))
        self.workers: int = _env_int("API_WORKERS", api_yaml.get("workers", 1))
        self.reload: bool = _env_bool("API_RELOAD", api_yaml.get("reload", False))

        # ── CORS ────────────────────────────────────────────────
        cors_origins_str = os.getenv(
            "CORS_ORIGINS",
            ",".join(api_yaml.get("cors_origins", ["*"])),
        )
        self.cors_origins: list = [
            o.strip() for o in cors_origins_str.split(",") if o.strip()
        ]

        # ── Rate Limiting ───────────────────────────────────────
        self.rate_limit_per_minute: int = _env_int(
            "RATE_LIMIT_PER_MINUTE",
            api_yaml.get("rate_limit_per_minute", 100),
        )

        # ── JWT Authentication ──────────────────────────────────
        self.jwt_secret: str = os.getenv("JWT_SECRET")
        if not self.jwt_secret:
            if _env_bool("ENFORCE_JWT_SECRET", True):
                raise ConfigError(
                    "JWT_SECRET is not set. "
                    "Generate one with: python -c \"import os; print(os.urandom(32).hex())\""
                )
            self.jwt_secret = "dev-secret-change-in-production"

        self.jwt_algorithm: str = api_yaml.get("jwt", {}).get("algorithm", "HS256")
        self.jwt_access_expire_minutes: int = _env_int(
            "JWT_ACCESS_EXPIRE_MINUTES",
            api_yaml.get("jwt", {}).get("access_expire_minutes", 15),
        )
        self.jwt_refresh_expire_days: int = _env_int(
            "JWT_REFRESH_EXPIRE_DAYS",
            api_yaml.get("jwt", {}).get("refresh_expire_days", 7),
        )

        # ── WebSocket ───────────────────────────────────────────
        ws_yaml = api_yaml.get("websocket", {})
        self.ws_heartbeat_interval: int = _env_int(
            "WS_HEARTBEAT_INTERVAL",
            ws_yaml.get("heartbeat_interval", 30),
        )
        self.ws_max_connections: int = _env_int(
            "WS_MAX_CONNECTIONS",
            ws_yaml.get("max_connections", 100),
        )

        # ── OpenAI / Copilot ────────────────────────────────────
        openai_yaml = api_yaml.get("openai", {})
        self.openai_api_key: str = os.getenv("OPENAI_API_KEY", openai_yaml.get("api_key", ""))
        self.openai_model: str = os.getenv(
            "OPENAI_MODEL", openai_yaml.get("model", "gpt-4o-mini")
        )
        self.openai_max_tokens: int = _env_int(
            "OPENAI_MAX_TOKENS", openai_yaml.get("max_tokens", 1024)
        )
        self.openai_temperature: float = _env_float(
            "OPENAI_TEMPERATURE", openai_yaml.get("temperature", 0.7)
        )

        # ── Trading Mode ────────────────────────────────────────
        self.trading_mode: str = os.getenv("TRADING_MODE", "paper").lower()
        if self.trading_mode not in ("paper", "live"):
            raise ConfigError(f"TRADING_MODE must be 'paper' or 'live', got '{self.trading_mode}'")

        # ── Paper Trading ───────────────────────────────────────
        self.paper_trading_enabled: bool = _env_bool("PAPER_TRADING_ENABLED", True)
        self.paper_trading_auto_create: bool = _env_bool("PAPER_TRADING_AUTO_CREATE", True)
        self.paper_trading_default_capital: float = _env_float(
            "PAPER_TRADING_DEFAULT_CAPITAL", 1000.0
        )
        self.paper_trading_fee_rate: float = _env_float(
            "PAPER_TRADING_FEE_RATE", 0.001
        )
        self.paper_trading_margin_rate: float = _env_float(
            "PAPER_TRADING_MARGIN_RATE", 0.1
        )

        # ── Base Currency ─────────────────────────────────────────
        self.base_currency: str = os.getenv("BASE_CURRENCY", "USDT").upper()
        if self.base_currency not in ("USDT", "USDC", "BUSD", "DAI"):
            raise ConfigError(
                f"BASE_CURRENCY must be a supported stablecoin, got '{self.base_currency}'. "
                f"Supported: USDT, USDC, BUSD, DAI"
            )

        # ── Subscription / SaaS ─────────────────────────────────
        self.default_subscription_tier: str = os.getenv(
            "DEFAULT_SUBSCRIPTION_TIER", "free"
        ).lower()
        self.subscription_trial_days: int = _env_int("SUBSCRIPTION_TRIAL_DAYS", 14)
        self.enable_subscription_enforcement: bool = _env_bool(
            "ENABLE_SUBSCRIPTION_ENFORCEMENT", True
        )

        # ── Security ────────────────────────────────────────────
        self.enforce_jwt_secret: bool = _env_bool("ENFORCE_JWT_SECRET", True)
        self.session_timeout_minutes: int = _env_int("SESSION_TIMEOUT_MINUTES", 15)
        self.max_login_attempts: int = _env_int("MAX_LOGIN_ATTEMPTS", 5)
        self.lockout_duration_minutes: int = _env_int("LOCKOUT_DURATION_MINUTES", 15)

        # ── Initial Capital ─────────────────────────────────────
        portfolio_yaml = config.get("portfolio", {})
        self.initial_capital: float = _env_float(
            "INITIAL_CAPITAL", portfolio_yaml.get("initial_capital", 10000.0)
        )

    @classmethod
    def from_env(cls) -> "APIConfig":
        """Create config from environment variables only."""
        return cls({})

    def validate(self) -> None:
        """
        Validate all configuration values.

        Raises ConfigError if any required setting is missing or invalid.
        Call this at startup to fail fast on misconfiguration.
        """
        errors = []

        if self.port < 1 or self.port > 65535:
            errors.append(f"API_PORT must be 1-65535, got {self.port}")

        if self.jwt_access_expire_minutes < 1:
            errors.append("JWT_ACCESS_EXPIRE_MINUTES must be >= 1")

        if self.jwt_refresh_expire_days < 1:
            errors.append("JWT_REFRESH_EXPIRE_DAYS must be >= 1")

        if self.ws_heartbeat_interval < 1:
            errors.append("WS_HEARTBEAT_INTERVAL must be >= 1")

        if self.ws_max_connections < 1:
            errors.append("WS_MAX_CONNECTIONS must be >= 1")

        if self.paper_trading_default_capital <= 0:
            errors.append("PAPER_TRADING_DEFAULT_CAPITAL must be > 0")

        if self.paper_trading_fee_rate < 0 or self.paper_trading_fee_rate > 1:
            errors.append("PAPER_TRADING_FEE_RATE must be 0-1")

        if self.paper_trading_margin_rate <= 0 or self.paper_trading_margin_rate > 1:
            errors.append("PAPER_TRADING_MARGIN_RATE must be 0-1")

        if self.initial_capital <= 0:
            errors.append("INITIAL_CAPITAL must be > 0")

        if self.rate_limit_per_minute < 1:
            errors.append("RATE_LIMIT_PER_MINUTE must be >= 1")

        if errors:
            raise ConfigError(
                "Configuration validation failed:\n" + "\n".join(f"  - {e}" for e in errors)
            )

    def to_dict(self) -> Dict[str, Any]:
        """Export configuration as dict (excluding secrets)."""
        return {
            "host": self.host,
            "port": self.port,
            "debug": self.debug,
            "workers": self.workers,
            "reload": self.reload,
            "cors_origins": self.cors_origins,
            "rate_limit_per_minute": self.rate_limit_per_minute,
            "jwt_algorithm": self.jwt_algorithm,
            "jwt_access_expire_minutes": self.jwt_access_expire_minutes,
            "jwt_refresh_expire_days": self.jwt_refresh_expire_days,
            "ws_heartbeat_interval": self.ws_heartbeat_interval,
            "ws_max_connections": self.ws_max_connections,
            "openai_model": self.openai_model,
            "openai_max_tokens": self.openai_max_tokens,
            "openai_temperature": self.openai_temperature,
            "base_currency": self.base_currency,
            "trading_mode": self.trading_mode,
            "paper_trading_enabled": self.paper_trading_enabled,
            "paper_trading_auto_create": self.paper_trading_auto_create,
            "paper_trading_default_capital": self.paper_trading_default_capital,
            "paper_trading_fee_rate": self.paper_trading_fee_rate,
            "paper_trading_margin_rate": self.paper_trading_margin_rate,
            "default_subscription_tier": self.default_subscription_tier,
            "subscription_trial_days": self.subscription_trial_days,
            "enable_subscription_enforcement": self.enable_subscription_enforcement,
            "initial_capital": self.initial_capital,
            "session_timeout_minutes": self.session_timeout_minutes,
            "max_login_attempts": self.max_login_attempts,
            "lockout_duration_minutes": self.lockout_duration_minutes,
        }


# Global singleton — instantiated at module load time so
# config is available during app startup.
api_config = APIConfig()
