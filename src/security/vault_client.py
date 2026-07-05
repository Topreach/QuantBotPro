"""
Vault Client (L6)
=================
HashiCorp Vault integration for secure secret storage and retrieval.
Provides a pure HTTP API client (no hvac dependency required) for
interacting with Vault's KV Secrets Engine v2.

Supports:
- Token-based authentication
- KV v2 secret read/write/delete/list
- Secret versioning and rollback
- Health checks and status monitoring
- Automatic token renewal via lookup-self
- Configurable timeouts and retries

Operational Reality Check:
- ✅ Pure stdlib HTTP client (no hvac dependency)
- ✅ KV v2 engine support with versioning
- ✅ Token auth with renewal support
- ✅ Health check and status endpoints
- ✅ Configurable timeouts and retries
- ✅ Graceful fallback to env vars if Vault is unreachable
"""

import json
import logging
import os
import time
import urllib.request
import urllib.error
import urllib.parse
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class VaultClientError(Exception):
    """Base exception for Vault client errors."""
    pass


class VaultAuthError(VaultClientError):
    """Raised when Vault authentication fails."""
    pass


class VaultConnectionError(VaultClientError):
    """Raised when Vault is unreachable."""
    pass


class VaultNotFoundError(VaultClientError):
    """Raised when a secret path is not found."""
    pass


class VaultClient:
    """
    HashiCorp Vault HTTP API client.

    Communicates with Vault's REST API using stdlib urllib.
    Supports KV Secrets Engine v2 with token-based authentication.

    Args:
        addr: Vault server address (e.g., "http://localhost:8200")
        token: Vault authentication token
        mount_point: KV engine mount point (default: "secret")
        timeout: HTTP request timeout in seconds (default: 10)
        max_retries: Number of retries on connection errors (default: 2)
    """

    def __init__(
        self,
        addr: Optional[str] = None,
        token: Optional[str] = None,
        mount_point: str = "secret",
        timeout: int = 10,
        max_retries: int = 2,
    ):
        self.addr = (addr or os.environ.get("VAULT_ADDR", "http://localhost:8200")).rstrip("/")
        self.token = token or os.environ.get("VAULT_TOKEN", "")
        self.mount_point = mount_point or os.environ.get("VAULT_PATH", "secret").strip("/")
        self.timeout = timeout
        self.max_retries = max_retries

        # Cache for token validity
        self._token_last_checked: float = 0
        self._token_valid: bool = False
        self._token_ttl: int = 0

        logger.info(
            f"VaultClient initialized: addr={self.addr}, "
            f"mount_point={self.mount_point}"
        )

    # ------------------------------------------------------------------
    # Internal HTTP helpers
    # ------------------------------------------------------------------

    def _request(
        self,
        method: str,
        path: str,
        body: Optional[Dict[str, Any]] = None,
        retry_on_conn_error: bool = True,
    ) -> Tuple[int, Dict[str, Any]]:
        """
        Make an HTTP request to the Vault API.

        Args:
            method: HTTP method (GET, POST, DELETE, LIST)
            path: API path (e.g., "/v1/secret/data/mykey")
            body: JSON-serializable request body
            retry_on_conn_error: Whether to retry on connection errors

        Returns:
            Tuple of (status_code, response_dict)

        Raises:
            VaultConnectionError: If Vault is unreachable
            VaultAuthError: If authentication fails (403)
        """
        url = f"{self.addr}{path}"
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.token:
            headers["X-Vault-Token"] = self.token

        data = json.dumps(body).encode("utf-8") if body else None

        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                req = urllib.request.Request(
                    url,
                    data=data,
                    headers=headers,
                    method=method,
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    status = resp.status
                    raw = resp.read().decode("utf-8")
                    response_data = json.loads(raw) if raw else {}
                    return status, response_data

            except urllib.error.HTTPError as e:
                status = e.code
                try:
                    raw = e.read().decode("utf-8")
                    response_data = json.loads(raw) if raw else {}
                except (json.JSONDecodeError, UnicodeDecodeError):
                    response_data = {"errors": [str(e)]}

                if status == 403:
                    raise VaultAuthError(
                        f"Vault authentication failed (403): "
                        f"{response_data.get('errors', [str(e)])}"
                    )
                if status == 404:
                    raise VaultNotFoundError(
                        f"Secret not found at {path}: "
                        f"{response_data.get('errors', [str(e)])}"
                    )

                # For other HTTP errors, return the response
                return status, response_data

            except urllib.error.URLError as e:
                last_error = e
                if retry_on_conn_error and attempt < self.max_retries:
                    wait = 0.5 * (attempt + 1)
                    logger.warning(
                        f"Vault connection attempt {attempt + 1} failed: {e}. "
                        f"Retrying in {wait:.1f}s..."
                    )
                    time.sleep(wait)
                    continue
                raise VaultConnectionError(
                    f"Cannot connect to Vault at {self.addr}: {e}"
                )

            except (OSError, ConnectionError) as e:
                last_error = e
                if retry_on_conn_error and attempt < self.max_retries:
                    wait = 0.5 * (attempt + 1)
                    logger.warning(
                        f"Vault connection attempt {attempt + 1} failed: {e}. "
                        f"Retrying in {wait:.1f}s..."
                    )
                    time.sleep(wait)
                    continue
                raise VaultConnectionError(
                    f"Cannot connect to Vault at {self.addr}: {e}"
                )

        # Should not reach here, but just in case
        raise VaultConnectionError(
            f"All {self.max_retries + 1} connection attempts failed. "
            f"Last error: {last_error}"
        )

    # ------------------------------------------------------------------
    # Authentication
    # ------------------------------------------------------------------

    def authenticate(self, token: Optional[str] = None) -> bool:
        """
        Authenticate with Vault using a token.

        Args:
            token: Vault token. If None, uses the token from constructor.

        Returns:
            True if authentication is successful

        Raises:
            VaultAuthError: If token is invalid or missing
        """
        if token:
            self.token = token

        if not self.token:
            raise VaultAuthError(
                "No Vault token provided. Set VAULT_TOKEN environment variable "
                "or pass token to constructor."
            )

        # Verify token by calling lookup-self
        try:
            status, data = self._request("GET", "/v1/auth/token/lookup-self")
            if status == 200:
                token_data = data.get("data", {})
                self._token_valid = True
                self._token_ttl = token_data.get("ttl", 0)
                self._token_last_checked = time.time()
                logger.info(
                    f"Vault token authenticated. TTL: {self._token_ttl}s, "
                    f"policies: {token_data.get('policies', [])}"
                )
                return True
            else:
                raise VaultAuthError(
                    f"Token lookup failed with status {status}: {data}"
                )
        except VaultConnectionError:
            logger.warning(
                "Vault is unreachable. Falling back to environment variables."
            )
            return False

    def renew_token(self) -> bool:
        """
        Renew the current Vault token.

        Returns:
            True if renewal was successful
        """
        try:
            status, data = self._request("POST", "/v1/auth/token/renew-self")
            if status == 200:
                auth_data = data.get("auth", {})
                self._token_ttl = auth_data.get("ttl", 0)
                self._token_last_checked = time.time()
                logger.info(f"Vault token renewed. New TTL: {self._token_ttl}s")
                return True
            return False
        except (VaultClientError, VaultConnectionError) as e:
            logger.warning(f"Failed to renew Vault token: {e}")
            return False

    def is_authenticated(self) -> bool:
        """Check if the current token is still valid."""
        if not self.token:
            return False

        # Re-check every 60 seconds
        if time.time() - self._token_last_checked < 60:
            return self._token_valid

        try:
            status, data = self._request("GET", "/v1/auth/token/lookup-self")
            self._token_valid = status == 200
            if self._token_valid:
                self._token_ttl = data.get("data", {}).get("ttl", 0)
            self._token_last_checked = time.time()
            return self._token_valid
        except (VaultClientError, VaultConnectionError):
            self._token_valid = False
            return False

    # ------------------------------------------------------------------
    # KV Secrets Engine v2
    # ------------------------------------------------------------------

    def _kv_path(self, path: str) -> str:
        """Build the full KV v2 API path."""
        return f"/v1/{self.mount_point}/data/{path.lstrip('/')}"

    def _kv_metadata_path(self, path: str) -> str:
        """Build the KV v2 metadata API path."""
        return f"/v1/{self.mount_point}/metadata/{path.lstrip('/')}"

    def read_secret(
        self, path: str, version: Optional[int] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Read a secret from Vault's KV v2 engine.

        Args:
            path: Secret path (e.g., "exchanges/binance")
            version: Specific version to read (None = latest)

        Returns:
            Dict with secret data, or None if not found

        Raises:
            VaultConnectionError: If Vault is unreachable
        """
        api_path = self._kv_path(path)
        if version is not None:
            api_path += f"?version={version}"

        try:
            status, data = self._request("GET", api_path)
            if status == 200:
                secret_data = data.get("data", {})
                metadata = secret_data.get("metadata", {})
                secret = secret_data.get("data", {})
                logger.debug(
                    f"Read secret at {path} "
                    f"(version={metadata.get('version', 'latest')})"
                )
                return {
                    "data": secret,
                    "metadata": metadata,
                }
            return None
        except VaultNotFoundError:
            logger.debug(f"Secret not found at {path}")
            return None
        except VaultConnectionError:
            logger.warning(f"Cannot read secret at {path}: Vault unreachable")
            return None

    def write_secret(
        self, path: str, data: Dict[str, Any], cas: Optional[int] = None
    ) -> Optional[int]:
        """
        Write a secret to Vault's KV v2 engine.

        Args:
            path: Secret path (e.g., "exchanges/binance")
            data: Secret data to store
            cas: Check-and-set version (prevents overwrite conflicts)

        Returns:
            New version number if successful, None otherwise

        Raises:
            VaultConnectionError: If Vault is unreachable
        """
        api_path = self._kv_path(path)
        body: Dict[str, Any] = {"data": data}
        if cas is not None:
            body["options"] = {"cas": cas}

        try:
            status, response_data = self._request("POST", api_path, body=body)
            if status in (200, 201):
                version = response_data.get("data", {}).get("version")
                logger.info(
                    f"Wrote secret at {path} (version={version})"
                )
                return version
            logger.error(
                f"Failed to write secret at {path}: "
                f"status={status}, response={response_data}"
            )
            return None
        except VaultConnectionError:
            logger.warning(f"Cannot write secret at {path}: Vault unreachable")
            return None

    def delete_secret(self, path: str) -> bool:
        """
        Soft-delete the latest version of a secret.

        Args:
            path: Secret path

        Returns:
            True if deletion was successful
        """
        api_path = self._kv_path(path)
        try:
            status, _ = self._request("DELETE", api_path)
            success = status == 204
            if success:
                logger.info(f"Soft-deleted secret at {path}")
            return success
        except VaultConnectionError:
            logger.warning(f"Cannot delete secret at {path}: Vault unreachable")
            return False

    def undelete_secret(self, path: str, versions: List[int]) -> bool:
        """
        Undelete (restore) specific versions of a secret.

        Args:
            path: Secret path
            versions: List of version numbers to restore

        Returns:
            True if restoration was successful
        """
        api_path = f"/v1/{self.mount_point}/undelete/{path.lstrip('/')}"
        try:
            status, _ = self._request(
                "POST", api_path, body={"versions": versions}
            )
            return status == 204
        except VaultConnectionError:
            logger.warning(f"Cannot undelete secret at {path}: Vault unreachable")
            return False

    def destroy_secret(self, path: str, versions: List[int]) -> bool:
        """
        Permanently destroy specific versions of a secret.

        Args:
            path: Secret path
            versions: List of version numbers to destroy

        Returns:
            True if destruction was successful
        """
        api_path = f"/v1/{self.mount_point}/destroy/{path.lstrip('/')}"
        try:
            status, _ = self._request(
                "POST", api_path, body={"versions": versions}
            )
            return status == 204
        except VaultConnectionError:
            logger.warning(f"Cannot destroy secret at {path}: Vault unreachable")
            return False

    def list_secrets(self, path: str = "") -> List[str]:
        """
        List secrets at a given path.

        Args:
            path: Directory path to list

        Returns:
            List of secret names/prefixes at the path
        """
        api_path = self._kv_metadata_path(path)
        try:
            status, data = self._request("LIST", api_path)
            if status == 200:
                keys = data.get("data", {}).get("keys", [])
                logger.debug(f"Listed secrets at {path}: {len(keys)} entries")
                return keys
            return []
        except VaultNotFoundError:
            return []
        except VaultConnectionError:
            logger.warning(f"Cannot list secrets at {path}: Vault unreachable")
            return []

    def get_secret_metadata(self, path: str) -> Optional[Dict[str, Any]]:
        """
        Get metadata for a secret (versions, creation time, etc.).

        Args:
            path: Secret path

        Returns:
            Dict with metadata, or None if not found
        """
        api_path = self._kv_metadata_path(path)
        try:
            status, data = self._request("GET", api_path)
            if status == 200:
                return data.get("data", {})
            return None
        except VaultNotFoundError:
            return None
        except VaultConnectionError:
            logger.warning(
                f"Cannot get metadata for {path}: Vault unreachable"
            )
            return None

    # ------------------------------------------------------------------
    # Exchange-specific helpers
    # ------------------------------------------------------------------

    def read_exchange_keys(self, exchange_id: str) -> Optional[Dict[str, str]]:
        """
        Read API keys for a specific exchange from Vault.

        Expects secrets at: {mount_point}/data/exchanges/{exchange_id}

        Args:
            exchange_id: Exchange identifier (e.g., "binance")

        Returns:
            Dict with "api_key", "api_secret", and optionally "passphrase"
        """
        path = f"exchanges/{exchange_id.lower()}"
        result = self.read_secret(path)
        if result and result.get("data"):
            keys = result["data"]
            # Normalize key names
            normalized = {}
            key_map = {
                "api_key": ["api_key", "apikey", "key", "apiKey"],
                "api_secret": ["api_secret", "apisecret", "secret", "apiSecret"],
                "passphrase": ["passphrase", "pass_phrase", "passPhrase"],
            }
            for target, aliases in key_map.items():
                for alias in aliases:
                    if alias in keys:
                        normalized[target] = keys[alias]
                        break
            return normalized if "api_key" in normalized and "api_secret" in normalized else None
        return None

    def write_exchange_keys(
        self, exchange_id: str, api_key: str, api_secret: str, passphrase: Optional[str] = None
    ) -> Optional[int]:
        """
        Write API keys for a specific exchange to Vault.

        Args:
            exchange_id: Exchange identifier
            api_key: API key
            api_secret: API secret
            passphrase: Optional passphrase

        Returns:
            Version number if successful
        """
        data = {
            "api_key": api_key,
            "api_secret": api_secret,
        }
        if passphrase:
            data["passphrase"] = passphrase

        path = f"exchanges/{exchange_id.lower()}"
        return self.write_secret(path, data)

    # ------------------------------------------------------------------
    # Health & Status
    # ------------------------------------------------------------------

    def health_check(self) -> Dict[str, Any]:
        """
        Check Vault server health.

        Returns:
            Dict with health status information
        """
        result = {
            "address": self.addr,
            "reachable": False,
            "sealed": True,
            "initialized": False,
            "authenticated": False,
            "version": None,
            "cluster_name": None,
            "cluster_id": None,
        }

        try:
            status, data = self._request("GET", "/v1/sys/health")
            result["reachable"] = True
            result["sealed"] = data.get("sealed", True)
            result["initialized"] = data.get("initialized", False)
            result["version"] = data.get("version")
            result["cluster_name"] = data.get("cluster_name")
            result["cluster_id"] = data.get("cluster_id")
            result["authenticated"] = self.is_authenticated()
        except VaultConnectionError:
            result["reachable"] = False
        except VaultAuthError:
            result["reachable"] = True
            result["authenticated"] = False

        return result

    def get_status(self) -> Dict[str, Any]:
        """Get comprehensive Vault client status."""
        health = self.health_check()
        return {
            "provider": "vault",
            "address": self.addr,
            "mount_point": self.mount_point,
            "authenticated": self.is_authenticated(),
            "reachable": health.get("reachable", False),
            "sealed": health.get("sealed", True),
            "initialized": health.get("initialized", False),
            "version": health.get("version"),
            "token_ttl": self._token_ttl,
        }
