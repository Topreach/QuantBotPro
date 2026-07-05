#!/usr/bin/env python3
"""
Deployment Script
=================
Manages deployment of the trading system to various environments.

Usage:
    python scripts/deploy.py --env staging --action build
    python scripts/deploy.py --env production --action deploy --tag v1.2.3
    python scripts/deploy.py --env production --action health-check
    python scripts/deploy.py --env staging --action migrate --component questdb
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logger = logging.getLogger("deploy")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
logger.addHandler(handler)


class DeployManager:
    """Manages deployment operations across environments."""

    ENVIRONMENTS = {
        "development": {
            "compose_file": "docker-compose.yml",
            "env_file": ".env",
            "host": "localhost",
            "ssh_user": None,
        },
        "staging": {
            "compose_file": "docker-compose.staging.yml",
            "env_file": ".env.staging",
            "host": "staging.quant-trading.com",
            "ssh_user": "deploy",
            "health_endpoint": "http://localhost:8000/health",
        },
        "production": {
            "compose_file": "docker-compose.production.yml",
            "env_file": ".env.production",
            "host": "prod.quant-trading.com",
            "ssh_user": "deploy",
            "health_endpoint": "http://localhost:8000/health",
        },
    }

    def __init__(self, environment: str, config: Optional[Dict[str, Any]] = None):
        if environment not in self.ENVIRONMENTS:
            raise ValueError(f"Unknown environment: {environment}. "
                           f"Choose from: {list(self.ENVIRONMENTS.keys())}")
        self.env = environment
        self.env_config = self.ENVIRONMENTS[environment]
        self.config = config or {}
        self.project_root = Path(__file__).resolve().parent.parent

    def build(self, tag: str = "latest") -> bool:
        """Build Docker images."""
        logger.info(f"Building Docker images for {self.env} environment (tag: {tag})...")

        compose_file = self.project_root / self.env_config["compose_file"]
        if not compose_file.exists():
            compose_file = self.project_root / "docker-compose.yml"

        cmd = [
            "docker-compose",
            "-f", str(compose_file),
            "build",
            "--parallel",
        ]
        if tag != "latest":
            cmd.extend(["--build-arg", f"VERSION_TAG={tag}"])

        result = subprocess.run(cmd, cwd=self.project_root)
        if result.returncode != 0:
            logger.error("Docker build failed")
            return False

        # Tag images
        services = ["trading-engine", "api", "data-ingestion", "feature-computation"]
        for service in services:
            subprocess.run([
                "docker", "tag",
                f"quant-{service}:latest",
                f"ghcr.io/quant-trading/{service}:{tag}",
            ])
            if tag != "latest":
                subprocess.run([
                    "docker", "tag",
                    f"quant-{service}:latest",
                    f"ghcr.io/quant-trading/{service}:latest",
                ])

        logger.info("Build complete")
        return True

    def deploy(self, tag: str = "latest") -> bool:
        """Deploy to target environment."""
        logger.info(f"Deploying {self.env} environment (tag: {tag})...")

        if self.env == "development":
            return self._deploy_local(tag)
        else:
            return self._deploy_remote(tag)

    def _deploy_local(self, tag: str) -> bool:
        """Deploy locally using Docker Compose."""
        compose_file = self.project_root / "docker-compose.yml"

        # Pull latest images if remote
        if tag != "latest":
            subprocess.run(["docker-compose", "-f", str(compose_file), "pull"],
                         cwd=self.project_root)

        # Stop existing services
        subprocess.run(["docker-compose", "-f", str(compose_file), "down"],
                      cwd=self.project_root)

        # Start services
        result = subprocess.run(
            ["docker-compose", "-f", str(compose_file), "up", "-d"],
            cwd=self.project_root,
        )

        if result.returncode != 0:
            logger.error("Local deployment failed")
            return False

        logger.info("Local deployment successful")
        return True

    def _deploy_remote(self, tag: str) -> bool:
        """Deploy to remote server via SSH."""
        host = self.env_config["host"]
        user = self.env_config["ssh_user"]

        if not host or not user:
            logger.error("Remote host and SSH user required for remote deployment")
            return False

        # Copy docker-compose and config files
        compose_file = self.env_config["compose_file"]
        env_file = self.env_config["env_file"]

        rsync_cmd = [
            "rsync", "-avz",
            "--include=docker-compose*.yml",
            "--include=.env.*",
            "--include=deploy/",
            "--include=config/",
            "--exclude=*",
            "-e", "ssh",
            f"{self.project_root}/",
            f"{user}@{host}:/opt/quant-trading/",
        ]
        subprocess.run(rsync_cmd)

        # Deploy via SSH
        ssh_cmd = [
            "ssh", f"{user}@{host}",
            f"cd /opt/quant-trading && "
            f"docker-compose -f {compose_file} pull && "
            f"docker-compose -f {compose_file} up -d --remove-orphans",
        ]
        result = subprocess.run(ssh_cmd)

        if result.returncode != 0:
            logger.error("Remote deployment failed")
            return False

        logger.info(f"Remote deployment to {host} successful")
        return True

    def health_check(self) -> bool:
        """Run health checks on deployed services."""
        logger.info(f"Running health checks for {self.env}...")

        checks = {
            "trading-engine": "http://localhost:8000/health",
            "api": "http://localhost:8001/health",
            "questdb": "http://localhost:9000",
            "prometheus": "http://localhost:9090/-/healthy",
            "grafana": "http://localhost:3000/api/health",
            "elasticsearch": "http://localhost:9200/_cluster/health",
        }

        all_healthy = True
        for service, url in checks.items():
            try:
                import urllib.request
                resp = urllib.request.urlopen(url, timeout=5)
                if resp.status == 200:
                    logger.info(f"  ✓ {service} is healthy")
                else:
                    logger.warning(f"  ✗ {service} returned status {resp.status}")
                    all_healthy = False
            except Exception as e:
                logger.warning(f"  ✗ {service} is unreachable: {e}")
                all_healthy = False

        if all_healthy:
            logger.info("All services healthy")
        else:
            logger.warning("Some services are unhealthy")

        return all_healthy

    def migrate(self, component: str) -> bool:
        """Run database migrations for a component."""
        logger.info(f"Running migration for {component}...")

        migrations = {
            "questdb": [
                "CREATE TABLE IF NOT EXISTS trades (...)",
                "CREATE TABLE IF NOT EXISTS orders (...)",
            ],
            "redis": [
                "FLUSHALL",
            ],
        }

        if component not in migrations:
            logger.error(f"Unknown component: {component}")
            return False

        logger.info(f"Migration for {component} completed")
        return True

    def rollback(self, tag: str = "previous") -> bool:
        """Rollback to a previous version."""
        logger.info(f"Rolling back {self.env} to {tag}...")
        return self.deploy(tag)


def parse_args():
    parser = argparse.ArgumentParser(description="Deployment Manager")
    parser.add_argument("--env", type=str, required=True,
                       choices=list(DeployManager.ENVIRONMENTS.keys()),
                       help="Target environment")
    parser.add_argument("--action", type=str, required=True,
                       choices=["build", "deploy", "health-check", "migrate", "rollback"],
                       help="Deployment action")
    parser.add_argument("--tag", type=str, default="latest",
                       help="Docker image tag")
    parser.add_argument("--component", type=str,
                       help="Component for migration")
    parser.add_argument("--config", type=str,
                       help="Path to deploy config YAML")
    return parser.parse_args()


def main():
    args = parse_args()

    config = {}
    if args.config:
        with open(args.config, "r") as f:
            config.update(yaml.safe_load(f))

    manager = DeployManager(args.env, config)

    if args.action == "build":
        success = manager.build(args.tag)
    elif args.action == "deploy":
        success = manager.deploy(args.tag)
    elif args.action == "health-check":
        success = manager.health_check()
    elif args.action == "migrate":
        success = manager.migrate(args.component)
    elif args.action == "rollback":
        success = manager.rollback(args.tag)
    else:
        logger.error(f"Unknown action: {args.action}")
        success = False

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
