"""
Startup Helpers
===============
Startup-time helpers for the API server.
Extracted from api/server.py to reduce file size and improve organization.
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)


async def _fetch_exchange_balances(app: Any) -> float:
    """Try to fetch real balances from all users' connected exchanges.

    Returns:
        The total USDT-equivalent balance across all connected exchanges,
        or 0.0 if no exchanges are connected or fetching fails.
    """
    from api.services.user_service import get_all_users
    from execution.exchange_client import ExchangeClient

    users = get_all_users()
    total_balance = 0.0
    exchange_count = 0

    for user in users:
        connections = user.get("exchange_connections", [])
        for conn in connections:
            if not conn.get("is_active", False):
                continue
            try:
                exchange_id = conn.get("exchange", "").lower()
                api_key = conn.get("api_key", "")
                api_secret = conn.get("api_secret", "")
                if not exchange_id or not api_key or not api_secret:
                    continue

                client = ExchangeClient(
                    exchange_id=exchange_id,
                    config={},
                    api_key=api_key,
                    api_secret=api_secret,
                )
                await client.connect()
                balance = await client.get_balance()
                await client.disconnect()

                usdt_balance = balance.get("USDT", {}).get("total", 0)
                btc_balance = balance.get("BTC", {}).get("total", 0)
                eth_balance = balance.get("ETH", {}).get("total", 0)

                conn_total = usdt_balance
                if btc_balance > 0:
                    conn_total += btc_balance * 60000
                if eth_balance > 0:
                    conn_total += eth_balance * 3000

                if conn_total > 0:
                    total_balance += conn_total
                    exchange_count += 1
                    logger.info(
                        f"Fetched exchange balance: {conn['label']} ({exchange_id}) = "
                        f"{conn_total:,.2f} USDT (USDT={usdt_balance}, BTC={btc_balance}, ETH={eth_balance})"
                    )

                    conn["balance"] = conn_total

            except Exception as e:
                logger.warning(
                    f"Failed to fetch balance for exchange connection "
                    f"'{conn.get('label', 'unknown')}': {e}"
                )

    if exchange_count > 0:
        logger.info(
            f"Total exchange balance across {exchange_count} connection(s): "
            f"{total_balance:,.2f} USDT"
        )
    else:
        logger.info("No exchange balances fetched (no active exchange connections)")

    return total_balance
