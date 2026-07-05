"""
WebSocket Manager
=================
Manages WebSocket connections for real-time data streaming to mobile clients.

Supports:
- Portfolio updates (equity, P&L, exposure changes)
- Position updates (new positions, closes, price changes)
- Alert notifications (real-time push)
- Heartbeat keepalive
"""

import asyncio
import json
import logging
import time
from typing import Any, Dict, List, Optional, Set

from fastapi import WebSocket, WebSocketDisconnect

from api.config import api_config

logger = logging.getLogger(__name__)


class WebSocketManager:
    """
    Manages WebSocket connections and message broadcasting.

    Features:
    - Connection tracking with metadata
    - Channel-based subscriptions
    - Heartbeat keepalive
    - Graceful disconnection handling
    """

    def __init__(self):
        self._connections: Dict[str, WebSocket] = {}
        self._metadata: Dict[str, Dict[str, Any]] = {}
        self._running = False
        self._heartbeat_task: Optional[asyncio.Task] = None

    async def start(self):
        """Start the WebSocket manager."""
        self._running = True
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
        logger.info("WebSocket manager started")

    async def stop(self):
        """Stop the WebSocket manager and disconnect all clients."""
        self._running = False

        if self._heartbeat_task:
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass
            self._heartbeat_task = None

        # Disconnect all clients
        for conn_id in list(self._connections.keys()):
            try:
                await self._connections[conn_id].close()
            except Exception:
                pass

        self._connections.clear()
        self._metadata.clear()
        logger.info("WebSocket manager stopped")

    async def connect(self, websocket: WebSocket, client_id: str, metadata: Optional[Dict[str, Any]] = None):
        """
        Accept a new WebSocket connection.

        Args:
            websocket: The WebSocket connection
            client_id: Unique client identifier
            metadata: Optional client metadata (e.g., api_key, user_agent)
        """
        await websocket.accept()
        self._connections[client_id] = websocket
        self._metadata[client_id] = {
            "connected_at": time.time(),
            "last_heartbeat": time.time(),
            **(metadata or {}),
        }

        logger.info(f"WebSocket client connected: {client_id}")
        await self._send(websocket, {
            "type": "connected",
            "client_id": client_id,
            "message": "Connected to Quant Trading System",
        })

    async def disconnect(self, client_id: str):
        """
        Disconnect a WebSocket client.

        Args:
            client_id: Client identifier to disconnect
        """
        if client_id in self._connections:
            try:
                await self._connections[client_id].close()
            except Exception:
                pass
            del self._connections[client_id]
            self._metadata.pop(client_id, None)
            logger.info(f"WebSocket client disconnected: {client_id}")

    async def broadcast(self, message: Dict[str, Any]):
        """
        Broadcast a message to all connected clients.

        Args:
            message: Message dict to broadcast
        """
        disconnected = []
        for client_id, ws in self._connections.items():
            try:
                await self._send(ws, message)
            except Exception as e:
                logger.warning(f"Failed to send to {client_id}: {e}")
                disconnected.append(client_id)

        for client_id in disconnected:
            await self.disconnect(client_id)

    async def send_to_client(self, client_id: str, message: Dict[str, Any]):
        """
        Send a message to a specific client.

        Args:
            client_id: Target client identifier
            message: Message dict to send
        """
        ws = self._connections.get(client_id)
        if ws is None:
            logger.warning(f"Client not found: {client_id}")
            return

        try:
            await self._send(ws, message)
        except Exception as e:
            logger.warning(f"Failed to send to {client_id}: {e}")
            await self.disconnect(client_id)

    async def broadcast_portfolio_update(self, data: Dict[str, Any]):
        """
        Broadcast portfolio update to all clients.

        Args:
            data: Portfolio update data
        """
        await self.broadcast({
            "type": "portfolio_update",
            "timestamp": int(time.time() * 1000),
            "data": data,
        })

    async def broadcast_position_update(self, data: Dict[str, Any]):
        """
        Broadcast position update to all clients.

        Args:
            data: Position update data
        """
        await self.broadcast({
            "type": "position_update",
            "timestamp": int(time.time() * 1000),
            "data": data,
        })

    async def broadcast_alert(self, alert: Dict[str, Any]):
        """
        Broadcast an alert to all clients.

        Args:
            alert: Alert data
        """
        await self.broadcast({
            "type": "alert",
            "timestamp": int(time.time() * 1000),
            "data": alert,
        })

    async def broadcast_risk_update(self, data: Dict[str, Any]):
        """
        Broadcast risk status update to all clients.

        Args:
            data: Risk update data
        """
        await self.broadcast({
            "type": "risk_update",
            "timestamp": int(time.time() * 1000),
            "data": data,
        })

    async def broadcast_candle_update(self, symbol: str, candle: Dict[str, Any]):
        """
        Broadcast a real-time candle update to all connected clients.

        Used by the prediction tick loop to push live OHLCV data
        for the active chart symbol.

        Args:
            symbol: Trading pair symbol (e.g. BTC/USDT)
            candle: Candle data dict with timestamp, open, high, low, close, volume
        """
        await self.broadcast({
            "type": "candle_update",
            "symbol": symbol,
            "timestamp": int(time.time() * 1000),
            "data": candle,
        })

    def get_connected_count(self) -> int:
        """Get number of connected clients."""
        return len(self._connections)

    def get_connected_clients(self) -> List[Dict[str, Any]]:
        """Get list of connected clients with metadata."""
        return [
            {
                "client_id": cid,
                "connected_at": meta.get("connected_at"),
                "metadata": {k: v for k, v in meta.items() if k != "connected_at"},
            }
            for cid, meta in self._metadata.items()
        ]

    async def _send(self, websocket: WebSocket, message: Dict[str, Any]):
        """Send a JSON message over WebSocket."""
        await websocket.send_json(message)

    async def _heartbeat_loop(self):
        """Send periodic heartbeats to keep connections alive."""
        while self._running:
            try:
                await asyncio.sleep(api_config.ws_heartbeat_interval)
                await self.broadcast({
                    "type": "heartbeat",
                    "timestamp": int(time.time() * 1000),
                })
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Heartbeat error: {e}")


async def handle_websocket(websocket: WebSocket, manager: WebSocketManager, client_id: str):
    """
    Handle an individual WebSocket connection lifecycle.

    Args:
        websocket: The WebSocket connection
        manager: WebSocketManager instance
        client_id: Unique client identifier
    """
    await manager.connect(websocket, client_id)

    try:
        while True:
            # Receive and process messages from client
            data = await websocket.receive_json()

            msg_type = data.get("type", "")

            if msg_type == "ping":
                await manager.send_to_client(client_id, {
                    "type": "pong",
                    "timestamp": int(time.time() * 1000),
                })

            elif msg_type == "subscribe":
                channels = data.get("channels", [])
                # Update client metadata with subscriptions
                if client_id in manager._metadata:
                    manager._metadata[client_id]["subscriptions"] = channels
                await manager.send_to_client(client_id, {
                    "type": "subscribed",
                    "channels": channels,
                })

            elif msg_type == "unsubscribe":
                channels = data.get("channels", [])
                if client_id in manager._metadata:
                    current = manager._metadata[client_id].get("subscriptions", [])
                    manager._metadata[client_id]["subscriptions"] = [
                        c for c in current if c not in channels
                    ]
                await manager.send_to_client(client_id, {
                    "type": "unsubscribed",
                    "channels": channels,
                })

    except WebSocketDisconnect:
        logger.info(f"WebSocket client disconnected: {client_id}")
    except Exception as e:
        logger.error(f"WebSocket error for {client_id}: {e}")
    finally:
        await manager.disconnect(client_id)
