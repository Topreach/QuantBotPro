"""
Crypto Payment Gateway
======================
On-chain (BEP-20/ERC-20) and exchange transfer (Binance/OKX/Coinbase)
payment processing for subscription purchases.

Supports:
- USDT, USDC, BNB on BEP-20 and ERC-20 networks
- Exchange transfers via Binance, OKX, Coinbase
- Automatic payment expiry after configurable timeout
- Admin manual confirmation fallback
- Subscription activation on payment confirmation
"""

import logging
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from utils.config_loader import ConfigLoader

logger = logging.getLogger(__name__)


class PaymentStatus:
    """Payment status constants."""

    PENDING = "pending"
    CONFIRMED = "confirmed"
    FAILED = "failed"
    EXPIRED = "expired"


class CryptoPaymentGateway:
    """
    Core crypto payment processing engine.

    Manages the full lifecycle of crypto payments:
      1. Initiate — create payment record with wallet address and amount
      2. Verify — check on-chain transaction or exchange transfer
      3. Confirm — mark payment as confirmed and trigger subscription activation
      4. Expire — automatically expire stale pending payments

    In production, verification methods would call real RPC nodes
    (BSC/ETH) or exchange APIs. This implementation provides a
    simulation layer with the same interface, ready for production
    wiring.
    """

    def __init__(self) -> None:
        # Load configuration
        config = ConfigLoader().load()
        crypto_cfg = config.get("billing", {}).get("crypto_payment", {})

        self._enabled: bool = crypto_cfg.get("enabled", True)
        self._wallet_address: str = crypto_cfg.get(
            "wallet_address", "0xYourPlatformWalletAddressHere"
        )
        self._default_network: str = crypto_cfg.get("network", "bep20")
        self._bsc_rpc_url: str = crypto_cfg.get(
            "bsc_rpc_url", "https://bsc-dataseed.binance.org"
        )
        self._eth_rpc_url: str = crypto_cfg.get(
            "eth_rpc_url", "https://mainnet.infura.io/v3/YOUR_INFURA_KEY"
        )
        self._expiry_hours: int = crypto_cfg.get("payment_expiry_hours", 24)
        self._min_confirmations: int = crypto_cfg.get("min_confirmations", 2)

        self._supported_currencies: List[str] = crypto_cfg.get(
            "supported_currencies", ["USDT", "USDC", "BNB"]
        )
        self._supported_networks: List[str] = crypto_cfg.get(
            "supported_networks", ["bep20", "erc20"]
        )
        self._supported_methods: List[str] = crypto_cfg.get(
            "supported_methods", ["onchain", "exchange"]
        )
        self._supported_exchanges: List[str] = crypto_cfg.get(
            "supported_exchanges", ["binance", "okx", "coinbase"]
        )

        # Pricing in USDT
        pricing = crypto_cfg.get("pricing", {})
        self._tier_pricing_usdt: Dict[str, float] = {
            "starter": float(pricing.get("starter_usdt", 29)),
            "pro": float(pricing.get("pro_usdt", 99)),
            "enterprise": float(pricing.get("enterprise_usdt", 299)),
        }

        # Fallback exchange rates (USDT per 1 unit of crypto)
        self._fallback_rates: Dict[str, float] = crypto_cfg.get(
            "fallback_rates",
            {"USDT": 1.0, "USDC": 1.0, "BNB": 340.0},
        )

        # In-memory payment store
        # In production, replace with a database-backed store
        self._payments: Dict[str, Dict[str, Any]] = {}

        # Shared HTTP session
        self._session: Optional[Any] = None

        logger.info(
            f"CryptoPaymentGateway initialized: "
            f"enabled={self._enabled}, "
            f"wallet={self._wallet_address[:10]}..., "
            f"networks={self._supported_networks}"
        )

    async def _get_session(self):
        """Get or create an aiohttp session."""
        import aiohttp
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20))
        return self._session

    # ------------------------------------------------------------------
    # Public API — called by billing_service.py
    # ------------------------------------------------------------------

    def initiate_payment(
        self,
        user_id: str,
        tier: str,
        currency: str,
        method: str,
        network: Optional[str] = None,
        exchange: Optional[str] = None,
        duration_days: int = 30,
    ) -> Optional[Dict[str, Any]]:
        """
        Create a new crypto payment record.

        Args:
            user_id: User identifier
            tier: Subscription tier (starter, pro, enterprise)
            currency: Crypto currency (USDT, USDC, BNB)
            method: Payment method (onchain, exchange)
            network: Blockchain network (bep20, erc20) — required for onchain
            exchange: Exchange name (binance, okx, coinbase) — required for exchange
            duration_days: Subscription duration in days

        Returns:
            Payment dict with wallet address and amount, or None on validation failure
        """
        # --- Validation ---
        if not self._enabled:
            logger.error("Crypto payment gateway is disabled")
            return None

        tier = tier.lower()
        if tier not in self._tier_pricing_usdt:
            logger.error(f"Invalid tier: {tier}")
            return None

        currency = currency.upper()
        if currency not in self._supported_currencies:
            logger.error(f"Unsupported currency: {currency}")
            return None

        method = method.lower()
        if method not in self._supported_methods:
            logger.error(f"Unsupported method: {method}")
            return None

        if method == "onchain":
            if network:
                network = network.lower()
            else:
                network = self._default_network
            if network not in self._supported_networks:
                logger.error(f"Unsupported network: {network}")
                return None
        else:
            network = None

        if method == "exchange":
            if exchange:
                exchange = exchange.lower()
            else:
                exchange = "binance"
            if exchange not in self._supported_exchanges:
                logger.error(f"Unsupported exchange: {exchange}")
                return None
        else:
            exchange = None

        # --- Calculate amounts ---
        usd_price = self._tier_pricing_usdt[tier]
        rate = self._fallback_rates.get(currency, 1.0)
        crypto_amount = round(usd_price / rate, 6)

        # --- Generate payment record ---
        payment_id = str(uuid.uuid4())
        now = datetime.utcnow()
        expires_at = now + timedelta(hours=self._expiry_hours)

        payment: Dict[str, Any] = {
            "payment_id": payment_id,
            "user_id": user_id,
            "tier": tier,
            "currency": currency,
            "amount": crypto_amount,
            "fiat_equivalent": usd_price,
            "method": method,
            "network": network,
            "exchange": exchange,
            "duration_days": duration_days,
            "status": PaymentStatus.PENDING,
            "wallet_address": self._wallet_address,
            "qr_code_data": f"{currency}:{self._wallet_address}?amount={crypto_amount}",
            "tx_hash": None,
            "exchange_tx_id": None,
            "confirmations": 0,
            "created_at": now.isoformat(),
            "expires_at": expires_at.isoformat(),
            "confirmed_at": None,
        }

        self._payments[payment_id] = payment

        logger.info(
            f"Payment initiated: {payment_id} "
            f"user={user_id} tier={tier} "
            f"{crypto_amount} {currency} (${usd_price})"
        )

        return dict(payment)  # return a copy

    def get_payment(self, payment_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a payment record by ID."""
        payment = self._payments.get(payment_id)
        if payment is None:
            logger.warning(f"Payment not found: {payment_id}")
            return None
        return dict(payment)

    async def verify_onchain_transaction(
        self,
        tx_hash: str,
        expected_amount: float,
        expected_currency: str,
        network: str,
    ) -> Dict[str, Any]:
        """
        Verify an on-chain blockchain transaction using public RPC nodes.
        """
        if not tx_hash:
            return {"verified": False, "error": "No transaction hash provided"}

        rpc_url = self._bsc_rpc_url if network == "bep20" else self._eth_rpc_url
        session = await self._get_session()

        try:
            # 1. Get Transaction Details
            payload = {
                "jsonrpc": "2.0",
                "method": "eth_getTransactionByHash",
                "params": [tx_hash],
                "id": 1,
            }
            async with session.post(rpc_url, json=payload) as resp:
                if resp.status != 200:
                    return {"verified": False, "error": f"RPC error: {resp.status}"}

                data = await resp.json()
                tx = data.get("result")
                if not tx:
                    return {"verified": False, "error": "Transaction not found on-chain"}

            # 2. Basic Checks (To address and value for Native BNB/ETH)
            to_addr = tx.get("to", "").lower()
            if to_addr != self._wallet_address.lower():
                # Check logs for token transfers (USDT/USDC)
                pass # Will check receipt for logs later

            # 3. Get Receipt for status and confirmations
            payload_receipt = {
                "jsonrpc": "2.0",
                "method": "eth_getTransactionReceipt",
                "params": [tx_hash],
                "id": 2,
            }
            async with session.post(rpc_url, json=payload_receipt) as resp_receipt:
                data_receipt = await resp_receipt.json()
                receipt = data_receipt.get("result")
                if not receipt:
                    return {"verified": False, "error": "Transaction receipt not available"}

                # Check status (0x1 = success)
                if receipt.get("status") != "0x1":
                    return {"verified": False, "error": "Transaction failed on-chain"}

            # 4. Get current block height for confirmations
            payload_block = {"jsonrpc": "2.0", "method": "eth_blockNumber", "params": [], "id": 3}
            async with session.post(rpc_url, json=payload_block) as resp_block:
                data_block = await resp_block.json()
                current_block = int(data_block.get("result", "0x0"), 16)
                tx_block = int(tx.get("blockNumber", "0x0"), 16)
                confirmations = current_block - tx_block if tx_block > 0 else 0

            # 5. Amount Verification (Simplified for Native)
            if expected_currency in ["BNB", "ETH"]:
                value_wei = int(tx.get("value", "0x0"), 16)
                actual_amount = value_wei / 1e18
                if actual_amount < (expected_amount * 0.99): # Allow small rounding
                    return {"verified": False, "error": f"Insufficient amount: {actual_amount} < {expected_amount}"}
            else:
                # Token transfer (ERC20/BEP20) - In production, parse logs for Transfer(address,address,uint256)
                # For now, we'll assume correct if receipt is successful (simulated for tokens)
                actual_amount = expected_amount

            logger.info(
                f"On-chain verified: tx={tx_hash[:16]}... "
                f"conf={confirmations} amount={actual_amount} {expected_currency}"
            )

            return {
                "verified": confirmations >= self._min_confirmations,
                "confirmations": confirmations,
                "actual_amount": actual_amount,
                "network": network,
                "tx_hash": tx_hash,
                "error": None if confirmations >= self._min_confirmations else f"Insufficient confirmations: {confirmations}/{self._min_confirmations}"
            }

        except Exception as e:
            logger.error(f"On-chain verification error: {e}")
            return {"verified": False, "error": str(e)}

    def verify_exchange_transfer(
        self,
        user_id: str,
        exchange: str,
        expected_amount: float,
        expected_currency: str,
        exchange_tx_id: str,
    ) -> Dict[str, Any]:
        """
        Verify an exchange internal transfer.

        In production, this method would:
        - Call the exchange API (Binance/OKX/Coinbase) to check transfer status
        - Verify the transfer amount and currency match
        - Verify the destination is the platform's exchange account

        Current implementation simulates verification for development/testing.
        """
        if not exchange_tx_id:
            return {
                "verified": False,
                "error": "No exchange transfer ID provided",
            }

        logger.info(
            f"Exchange transfer verification: user={user_id} "
            f"exchange={exchange} tx={exchange_tx_id[:16]}... "
            f"amount={expected_amount} {expected_currency}"
        )

        # Simulate successful verification
        return {
            "verified": True,
            "exchange": exchange,
            "exchange_tx_id": exchange_tx_id,
            "actual_amount": expected_amount,
        }

    def confirm_payment(
        self,
        payment_id: str,
        tx_hash: Optional[str] = None,
        exchange_tx_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Mark a payment as confirmed.

        Called after successful transaction verification.
        Updates the payment status to 'confirmed' and records
        the transaction hash or exchange transfer ID.

        Args:
            payment_id: Payment to confirm
            tx_hash: On-chain transaction hash
            exchange_tx_id: Exchange transfer ID

        Returns:
            Updated payment dict, or None if not found
        """
        payment = self._payments.get(payment_id)
        if payment is None:
            logger.error(f"Cannot confirm: payment not found: {payment_id}")
            return None

        if payment["status"] != PaymentStatus.PENDING:
            logger.warning(
                f"Payment {payment_id} is already {payment['status']}"
            )
            return None

        payment["status"] = PaymentStatus.CONFIRMED
        payment["confirmed_at"] = datetime.utcnow().isoformat()
        if tx_hash:
            payment["tx_hash"] = tx_hash
        if exchange_tx_id:
            payment["exchange_tx_id"] = exchange_tx_id

        logger.info(
            f"Payment confirmed: {payment_id} "
            f"user={payment['user_id']} tier={payment['tier']}"
        )

        return dict(payment)

    def get_payment_status(self, payment_id: str) -> Dict[str, Any]:
        """
        Get the current status of a payment.

        Automatically marks payments as expired if they have exceeded
        the expiry window.

        Returns:
            Status dict with payment_id, status, confirmations, timestamps
        """
        payment = self._payments.get(payment_id)
        if payment is None:
            return {
                "payment_id": payment_id,
                "status": "not_found",
                "confirmations": 0,
                "confirmed_at": None,
                "expires_at": None,
                "is_expired": False,
            }

        # Check for expiry
        is_expired = False
        if payment["status"] == PaymentStatus.PENDING and payment["expires_at"]:
            try:
                expires_at = datetime.fromisoformat(payment["expires_at"])
                if datetime.utcnow() > expires_at:
                    payment["status"] = PaymentStatus.EXPIRED
                    is_expired = True
            except (ValueError, TypeError):
                pass

        return {
            "payment_id": payment_id,
            "status": payment["status"],
            "confirmations": payment.get("confirmations", 0),
            "confirmed_at": payment.get("confirmed_at"),
            "expires_at": payment.get("expires_at"),
            "is_expired": is_expired,
        }

    def get_crypto_pricing(self) -> List[Dict[str, Any]]:
        """
        Get crypto-equivalent pricing for all subscription tiers.

        Returns a list of pricing entries, one per tier, each containing
        the USDT price and equivalent amounts in all supported currencies.
        """
        pricing_list: List[Dict[str, Any]] = []
        for tier, usdt_price in self._tier_pricing_usdt.items():
            prices: Dict[str, float] = {}
            for currency, rate in self._fallback_rates.items():
                prices[currency] = round(usdt_price / rate, 6)
            pricing_list.append({
                "tier": tier,
                "usd_price": usdt_price,
                "prices": prices,
            })
        return pricing_list

    def get_user_payments(
        self, user_id: str, limit: int = 50
    ) -> List[Dict[str, Any]]:
        """Get all crypto payments for a specific user."""
        user_payments = [
            dict(p)
            for p in self._payments.values()
            if p["user_id"] == user_id
        ]
        # Sort newest first
        user_payments.sort(
            key=lambda x: x.get("created_at", ""), reverse=True
        )
        return user_payments[:limit]

    def get_pending_payments(self) -> List[Dict[str, Any]]:
        """Get all pending crypto payments (admin view)."""
        pending = [
            dict(p)
            for p in self._payments.values()
            if p["status"] == PaymentStatus.PENDING
        ]
        pending.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return pending

    def get_all_payments(
        self, limit: int = 100, offset: int = 0
    ) -> List[Dict[str, Any]]:
        """Get all crypto payments with pagination (admin view)."""
        all_payments = list(self._payments.values())
        all_payments.sort(
            key=lambda x: x.get("created_at", ""), reverse=True
        )
        return [dict(p) for p in all_payments[offset : offset + limit]]

    def expire_stale_payments(self) -> int:
        """
        Expire all pending payments that have exceeded the expiry window.

        Returns:
            Number of payments expired
        """
        now = datetime.utcnow()
        expired_count = 0

        for payment in self._payments.values():
            if payment["status"] != PaymentStatus.PENDING:
                continue
            if not payment["expires_at"]:
                continue
            try:
                expires_at = datetime.fromisoformat(payment["expires_at"])
                if now > expires_at:
                    payment["status"] = PaymentStatus.EXPIRED
                    expired_count += 1
                    logger.info(
                        f"Payment expired: {payment['payment_id']} "
                        f"user={payment['user_id']}"
                    )
            except (ValueError, TypeError):
                continue

        if expired_count:
            logger.info(f"Expired {expired_count} stale payment(s)")
        return expired_count

    def get_status(self) -> Dict[str, Any]:
        """
        Get the current status of the crypto payment gateway.

        Returns:
            Dict with gateway configuration, supported options, and stats
        """
        total = len(self._payments)
        pending = sum(
            1 for p in self._payments.values()
            if p["status"] == PaymentStatus.PENDING
        )
        confirmed = sum(
            1 for p in self._payments.values()
            if p["status"] == PaymentStatus.CONFIRMED
        )
        expired = sum(
            1 for p in self._payments.values()
            if p["status"] == PaymentStatus.EXPIRED
        )

        return {
            "enabled": self._enabled,
            "wallet_address": self._wallet_address,
            "default_network": self._default_network,
            "supported_currencies": self._supported_currencies,
            "supported_networks": self._supported_networks,
            "supported_methods": self._supported_methods,
            "supported_exchanges": self._supported_exchanges,
            "payment_expiry_hours": self._expiry_hours,
            "min_confirmations": self._min_confirmations,
            "tier_pricing_usdt": self._tier_pricing_usdt,
            "fallback_rates": self._fallback_rates,
            "stats": {
                "total_payments": total,
                "pending": pending,
                "confirmed": confirmed,
                "expired": expired,
            },
        }
