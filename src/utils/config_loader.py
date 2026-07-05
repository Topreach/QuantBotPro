"""
Configuration Loader
====================
Loads and merges YAML configuration files with environment-specific overrides.
Supports base.yaml + {environment}.yaml merging with deep merge strategy.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional
import yaml
from pydantic import BaseModel, Field


class ConfigError(Exception):
    """Raised when configuration loading fails."""
    pass


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deep merge two dictionaries. Nested dictionaries are merged recursively.
    Values from override take precedence over base.
    """
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


class ConfigLoader:
    """
    Thread-safe configuration loader with caching.
    
    Usage:
        config = ConfigLoader().load()
        config = ConfigLoader().load(environment="production")
    """
    
    _instance = None
    _config: Optional[Dict[str, Any]] = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        self.config_dir = Path(__file__).parent.parent.parent / "config"
    
    def load(self, environment: Optional[str] = None) -> Dict[str, Any]:
        """
        Load and merge configuration.
        
        Args:
            environment: Override environment (development, staging, production).
                         If None, reads from ENVIRONMENT env var or defaults to 'development'.
        
        Returns:
            Dict with merged configuration.
        """
        if self._config is not None:
            return self._config
        
        # Determine environment
        if environment is None:
            environment = os.getenv("ENVIRONMENT", "development")
        
        # Load base config
        base_path = self.config_dir / "base.yaml"
        if not base_path.exists():
            raise ConfigError(f"Base configuration not found: {base_path}")
        
        with open(base_path, "r") as f:
            config = yaml.safe_load(f)
        
        # Load environment-specific overrides
        env_path = self.config_dir / f"{environment}.yaml"
        if env_path.exists():
            with open(env_path, "r") as f:
                env_config = yaml.safe_load(f)
            config = deep_merge(config, env_config)
        
        # Set environment
        config["system"]["environment"] = environment
        
        self._config = config
        return config
    
    def reload(self, environment: Optional[str] = None) -> Dict[str, Any]:
        """Force reload configuration."""
        self._config = None
        return self.load(environment)
    
    def get(self, key_path: str, default: Any = None) -> Any:
        """
        Get a config value using dot-separated key path.
        
        Example:
            config.get("data.ingestion.exchanges.binance.enabled")
        """
        if self._config is None:
            self.load()
        
        keys = key_path.split(".")
        value = self._config
        for key in keys:
            if isinstance(value, dict):
                value = value.get(key)
                if value is None:
                    return default
            else:
                return default
        return value


# Pydantic models for type-safe config access
class ExchangeConfig(BaseModel):
    enabled: bool = True
    ws_endpoint: str = ""
    rest_endpoint: str = ""
    rate_limit: int = 600
    taker_fee: float = 0.001
    maker_fee: float = 0.001
    min_order_usd: float = 10.0


class RiskConfig(BaseModel):
    max_drawdown: float = 0.15
    daily_loss_limit: float = 0.05
    weekly_loss_limit: float = 0.10
    max_exposure: float = 1.0
    max_position_pct: float = 0.50
    max_leverage: float = 3.0
    correlation_threshold: float = 0.70


class SystemConfig(BaseModel):
    name: str = "Quantitative Trading System"
    version: str = "1.0.0"
    environment: str = "development"
    log_level: str = "INFO"
    timezone: str = "UTC"


# Singleton instance
config_loader = ConfigLoader()


def get_config(environment: Optional[str] = None) -> Dict[str, Any]:
    """Convenience function to get configuration."""
    return config_loader.load(environment)
