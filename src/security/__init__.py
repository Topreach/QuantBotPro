"""
Security Module (L6)
====================
Enterprise-grade security infrastructure including:
- KeyManager: Secure API key and secret management with Vault support
- VaultClient: HashiCorp Vault integration for secret storage
- TOTPManager: Time-based one-time password for 2FA/MFA
"""

from src.security.key_manager import KeyManager, KeyManagerError, KeyNotFoundError, KeyDecryptionError
from src.security.vault_client import VaultClient, VaultClientError, VaultAuthError, VaultConnectionError, VaultNotFoundError
from src.security.totp_manager import TOTPManager, verify_totp, generate_totp_secret, generate_totp_uri, generate_backup_codes

__all__ = [
    # Key Manager
    "KeyManager",
    "KeyManagerError",
    "KeyNotFoundError",
    "KeyDecryptionError",
    # Vault Client
    "VaultClient",
    "VaultClientError",
    "VaultAuthError",
    "VaultConnectionError",
    "VaultNotFoundError",
    # TOTP / 2FA
    "TOTPManager",
    "verify_totp",
    "generate_totp_secret",
    "generate_totp_uri",
    "generate_backup_codes",
]
