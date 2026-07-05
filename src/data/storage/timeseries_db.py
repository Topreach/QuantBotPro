"""
Time-Series Database Client
===========================
Client for QuestDB/TimescaleDB for efficient storage and retrieval
of market data, features, and signals.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime, timezone

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class TimeSeriesDB:
    """
    Time-series database client for market data storage.
    
    Supports QuestDB (primary) with fallback to Parquet files.
    Provides efficient storage and retrieval of OHLCV, tick, and feature data.
    """
    
    def __init__(
        self,
        db_type: str = "questdb",
        host: str = "localhost",
        port: int = 9000,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.db_type = db_type
        self.host = host
        self.port = port
        self.config = config or {}
        self._connection = None
    
    async def connect(self) -> bool:
        """Connect to the database."""
        try:
            if self.db_type == "questdb":
                # QuestDB HTTP endpoint
                import aiohttp
                self._connection = aiohttp.ClientSession(
                    base_url=f"http://{self.host}:{self.port}"
                )
            elif self.db_type == "timescaledb":
                # TimescaleDB via asyncpg
                import asyncpg
                self._connection = await asyncpg.connect(
                    host=self.host,
                    port=self.port or 5432,
                    user=self.config.get("user", "admin"),
                    password=self.config.get("password", ""),
                    database=self.config.get("database", "quant"),
                )
            logger.info(f"Connected to {self.db_type} at {self.host}:{self.port}")
            return True
        except Exception as e:
            logger.error(f"Failed to connect to {self.db_type}: {e}")
            return False
    
    async def disconnect(self):
        """Disconnect from the database."""
        try:
            if self._connection:
                if self.db_type == "questdb":
                    await self._connection.close()
                elif self.db_type == "timescaledb":
                    await self._connection.close()
            logger.info(f"Disconnected from {self.db_type}")
        except Exception as e:
            logger.error(f"Error disconnecting: {e}")
    
    async def write_ohlcv(self, df: pd.DataFrame, symbol: str, exchange: str):
        """
        Write OHLCV data to database.
        
        Args:
            df: DataFrame with columns [timestamp, open, high, low, close, volume]
            symbol: Trading pair symbol
            exchange: Exchange name
        """
        if df.empty:
            return
        
        try:
            if self.db_type == "questdb":
                await self._write_questdb(df, "ohlcv", symbol, exchange)
            elif self.db_type == "timescaledb":
                await self._write_timescaledb(df, "ohlcv", symbol, exchange)
            else:
                # Fallback: write to Parquet
                self._write_parquet(df, "ohlcv", symbol, exchange)
        except Exception as e:
            logger.error(f"Failed to write OHLCV data: {e}")
    
    async def write_ticks(self, df: pd.DataFrame, symbol: str, exchange: str):
        """Write tick data to database."""
        if df.empty:
            return
        
        try:
            if self.db_type == "questdb":
                await self._write_questdb(df, "ticks", symbol, exchange)
            elif self.db_type == "timescaledb":
                await self._write_timescaledb(df, "ticks", symbol, exchange)
            else:
                self._write_parquet(df, "ticks", symbol, exchange)
        except Exception as e:
            logger.error(f"Failed to write tick data: {e}")
    
    async def write_features(self, df: pd.DataFrame, symbol: str, version: str = "v1.0.0"):
        """Write feature data to database."""
        if df.empty:
            return
        
        try:
            if self.db_type == "questdb":
                await self._write_questdb(df, "features", symbol, version)
            elif self.db_type == "timescaledb":
                await self._write_timescaledb(df, "features", symbol, version)
            else:
                self._write_parquet(df, "features", symbol, version)
        except Exception as e:
            logger.error(f"Failed to write feature data: {e}")
    
    async def read_ohlcv(
        self,
        symbol: str,
        exchange: str,
        start_time: Optional[int] = None,
        end_time: Optional[int] = None,
        limit: int = 1000,
    ) -> pd.DataFrame:
        """Read OHLCV data from database."""
        try:
            if self.db_type == "questdb":
                return await self._read_questdb("ohlcv", symbol, exchange, start_time, end_time, limit)
            elif self.db_type == "timescaledb":
                return await self._read_timescaledb("ohlcv", symbol, exchange, start_time, end_time, limit)
            else:
                return self._read_parquet("ohlcv", symbol, exchange, start_time, end_time, limit)
        except Exception as e:
            logger.error(f"Failed to read OHLCV data: {e}")
            return pd.DataFrame()
    
    async def _write_questdb(self, df: pd.DataFrame, table: str, *tags):
        """Write to QuestDB via HTTP endpoint."""
        if not self._connection:
            return
        
        # Prepare data for QuestDB ILP format
        lines = []
        for idx, row in df.iterrows():
            timestamp = int(idx.timestamp() * 1_000_000_000) if hasattr(idx, 'timestamp') else int(idx * 1_000_000)
            tags_str = ",".join(str(t) for t in tags)
            
            # Build column values
            cols = []
            for col in df.columns:
                val = row[col]
                if isinstance(val, (int, float)):
                    cols.append(f"{col}={val}")
                elif isinstance(val, str):
                    cols.append(f"{col}=\"{val}\"")
            
            line = f"{table},{tags_str} {','.join(cols)} {timestamp}"
            lines.append(line)
        
        # Send via HTTP
        data = "\n".join(lines)
        async with self._connection.post("/imp", data=data) as response:
            if response.status != 200:
                logger.error(f"QuestDB write error: {await response.text()}")
    
    async def _write_timescaledb(self, df: pd.DataFrame, table: str, *tags):
        """Write to TimescaleDB."""
        # Implementation would use asyncpg COPY or INSERT
        pass
    
    def _write_parquet(self, df: pd.DataFrame, table: str, *tags):
        """Write to Parquet file as fallback."""
        import os
        from pathlib import Path
        
        data_dir = Path(__file__).parent.parent.parent.parent / "data" / "processed"
        tag_str = "_".join(str(t).replace("/", "_") for t in tags)
        filename = f"{table}_{tag_str}.parquet"
        filepath = data_dir / filename
        
        # Append or create
        if filepath.exists():
            existing = pd.read_parquet(filepath)
            df = pd.concat([existing, df]).drop_duplicates(subset=["timestamp"] if "timestamp" in df.columns else None)
        
        df.to_parquet(filepath, compression="snappy")
        logger.debug(f"Wrote {len(df)} rows to {filepath}")
    
    async def _read_questdb(
        self, table: str, *args, start_time=None, end_time=None, limit=1000
    ) -> pd.DataFrame:
        """Read from QuestDB via HTTP endpoint."""
        if not self._connection:
            return pd.DataFrame()
        
        # Build query
        tags = list(args)
        symbol = tags[0] if len(tags) > 0 else ""
        exchange = tags[1] if len(tags) > 1 else ""
        
        query = f"SELECT * FROM '{table}' WHERE 1=1"
        if symbol:
            query += f" AND symbol='{symbol}'"
        if exchange:
            query += f" AND exchange='{exchange}'"
        if start_time:
            query += f" AND timestamp >= {start_time}"
        if end_time:
            query += f" AND timestamp <= {end_time}"
        query += f" LIMIT {limit}"
        
        async with self._connection.get("/exec", params={"query": query}) as response:
            if response.status == 200:
                data = await response.json()
                if data.get("dataset"):
                    columns = data.get("columns", [])
                    col_names = [c["name"] for c in columns]
                    return pd.DataFrame(data["dataset"], columns=col_names)
        
        return pd.DataFrame()
    
    async def _read_timescaledb(self, table: str, *args, **kwargs) -> pd.DataFrame:
        """Read from TimescaleDB."""
        return pd.DataFrame()
    
    def _read_parquet(self, table: str, *args, **kwargs) -> pd.DataFrame:
        """Read from Parquet file."""
        from pathlib import Path
        
        data_dir = Path(__file__).parent.parent.parent.parent / "data" / "processed"
        tags = list(args)
        tag_str = "_".join(str(t).replace("/", "_") for t in tags)
        filename = f"{table}_{tag_str}.parquet"
        filepath = data_dir / filename
        
        if filepath.exists():
            return pd.read_parquet(filepath)
        return pd.DataFrame()
