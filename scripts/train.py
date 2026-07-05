#!/usr/bin/env python3
"""
Model Training Script
=====================
Trains and updates ML models used by the trading system:
- Bayesian GMM regime detection model
- Conditional expectation model
- Feature store registration

Usage:
    python scripts/train.py --model regime --symbol BTCUSDT --start 2023-01-01 --end 2024-01-01
    python scripts/train.py --model conditional --symbols BTCUSDT,ETHUSDT --output models/
    python scripts/train.py --register-features --feature-store feature_repo/
    python scripts/train.py --all --start 2023-01-01 --end 2024-06-01
"""

import argparse
import asyncio
import json
import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.ingestion.binance_connector import BinanceConnector
from src.data.features.feature_engine import FeatureEngine
from src.data.features.feature_store import FeatureStoreManager
from src.regime.bayesian_gmm import BayesianGMM
from src.regime.structural_breaks import StructuralBreakDetector
from src.expectation.conditional_model import ConditionalExpectationModel
from src.monitoring.structured_logger import StructuredLogger

logger = StructuredLogger().get_logger("train", "scripts")


class ModelTrainer:
    """Trains and manages ML models for the trading system."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.models_dir = Path(config.get("models_dir", "models"))
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.feature_engine = FeatureEngine(config.get("features", {}))

    async def fetch_training_data(
        self,
        symbols: List[str],
        start_date: datetime,
        end_date: datetime,
        timeframe: str = "1h",
    ) -> Dict[str, pd.DataFrame]:
        """Fetch historical data for training."""
        connector = BinanceConnector({"testnet": False})
        await connector.connect()

        data = {}
        for symbol in symbols:
            logger.info(f"Fetching data for {symbol}...")
            all_ohlcv = []
            current_start = start_date
            while current_start < end_date:
                chunk_end = min(current_start + timedelta(days=30), end_date)
                ohlcv = await connector.fetch_ohlcv(
                    symbol=symbol,
                    timeframe=timeframe,
                    start_time=int(current_start.timestamp() * 1000),
                    end_time=int(chunk_end.timestamp() * 1000),
                    limit=1000,
                )
                all_ohlcv.extend(ohlcv)
                current_start = chunk_end

            if all_ohlcv:
                df = pd.DataFrame([o.to_dict() for o in all_ohlcv])
                df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
                df.set_index("timestamp", inplace=True)
                df.sort_index(inplace=True)
                data[symbol] = df
                logger.info(f"Loaded {len(df)} candles for {symbol}")

        await connector.disconnect()
        return data

    def train_regime_model(
        self, data: Dict[str, pd.DataFrame]
    ) -> BayesianGMM:
        """Train Bayesian GMM regime detection model."""
        logger.info("Training regime detection model...")

        # Combine features across symbols
        all_features = []
        for symbol, df in data.items():
            features = self.feature_engine.compute_features(df)
            if features is not None and not features.empty:
                # Select key features for regime detection
                regime_features = [
                    col for col in features.columns
                    if any(k in col for k in ["volatility", "return", "momentum", "rsi"])
                ][:10]  # Limit to top 10 features
                if regime_features:
                    all_features.append(features[regime_features])

        if not all_features:
            raise ValueError("No features available for training")

        combined = pd.concat(all_features).dropna()
        logger.info(f"Training on {len(combined)} samples with {len(combined.columns)} features")

        # Train model
        model = BayesianGMM(
            n_components=self.config.get("n_regimes", 4),
            random_state=42,
        )
        model.fit(combined)

        # Save model
        path = self.models_dir / "regime_model.pkl"
        model.save(str(path))
        logger.info(f"Regime model saved to {path}")

        # Log regime characteristics
        characteristics = model.get_regime_characteristics()
        for regime_id, chars in characteristics.items():
            logger.info(f"Regime {regime_id}: {json.dumps(chars, default=str)}")

        return model

    def train_conditional_model(
        self, data: Dict[str, pd.DataFrame]
    ) -> ConditionalExpectationModel:
        """Train conditional expectation model."""
        logger.info("Training conditional expectation model...")

        model = ConditionalExpectationModel(
            learning_rate=self.config.get("learning_rate", 0.01),
            n_estimators=self.config.get("n_estimators", 100),
        )

        for symbol, df in data.items():
            features = self.feature_engine.compute_features(df)
            if features is None or features.empty:
                continue

            # Compute forward returns as target
            returns = df["close"].pct_change().shift(-1).values[:-1]
            feature_data = features.iloc[:-1].dropna()

            if len(feature_data) > 100:
                model.fit(feature_data, returns[: len(feature_data)])
                logger.info(f"Trained on {len(feature_data)} samples from {symbol}")

        # Save model
        path = self.models_dir / "conditional_model.pkl"
        model.save(str(path))
        logger.info(f"Conditional model saved to {path}")

        return model

    def register_feature_store(
        self, data: Dict[str, pd.DataFrame]
    ):
        """Register features with Feast feature store."""
        logger.info("Registering features with Feast feature store...")

        manager = FeatureStoreManager(
            repo_path=self.config.get("feature_repo", "feature_repo"),
        )
        manager.initialize()

        for symbol, df in data.items():
            features = self.feature_engine.compute_features(df)
            if features is not None and not features.empty:
                # Add symbol column
                features["symbol"] = symbol
                features["timestamp"] = features.index

                # Write to feature store
                manager.write_features(
                    feature_view="market_features",
                    df=features.reset_index(drop=True),
                )
                logger.info(f"Registered {len(features)} feature rows for {symbol}")

        logger.info("Feature store registration complete")


def parse_args():
    parser = argparse.ArgumentParser(description="Model Training Script")
    parser.add_argument("--model", type=str, choices=["regime", "conditional", "all"],
                        default="all", help="Model type to train")
    parser.add_argument("--symbols", type=str, default="BTCUSDT,ETHUSDT",
                        help="Comma-separated list of symbols")
    parser.add_argument("--start", type=str, default="2023-01-01",
                        help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default="2024-01-01",
                        help="End date (YYYY-MM-DD)")
    parser.add_argument("--timeframe", type=str, default="1h",
                        help="OHLCV timeframe")
    parser.add_argument("--output", type=str, default="models",
                        help="Output directory for trained models")
    parser.add_argument("--config", type=str, help="Path to training config YAML")
    parser.add_argument("--register-features", action="store_true",
                        help="Register features with Feast feature store")
    return parser.parse_args()


async def main():
    args = parse_args()

    config = {"models_dir": args.output}
    if args.config:
        with open(args.config, "r") as f:
            config.update(yaml.safe_load(f))

    symbols = [s.strip() for s in args.symbols.split(",")]
    start_date = datetime.strptime(args.start, "%Y-%m-%d")
    end_date = datetime.strptime(args.end, "%Y-%m-%d")

    trainer = ModelTrainer(config)

    # Fetch training data
    data = await trainer.fetch_training_data(
        symbols=symbols,
        start_date=start_date,
        end_date=end_date,
        timeframe=args.timeframe,
    )

    if not data:
        logger.error("No training data available")
        return

    # Train models
    if args.model in ("regime", "all"):
        trainer.train_regime_model(data)

    if args.model in ("conditional", "all"):
        trainer.train_conditional_model(data)

    # Register feature store
    if args.register_features:
        trainer.register_feature_store(data)

    logger.info("Training complete")


if __name__ == "__main__":
    asyncio.run(main())
