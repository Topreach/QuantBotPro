"""
Auth Service
============
Handles API key validation, JWT token management, and 2FA/MFA support.
"""

import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional, Tuple

from api.config import api_config
from api.middleware import JWTAuthMiddleware, UnauthorizedException, set_jwt_auth_instance, get_jwt_auth_instance
from api.services.user_service import (
    get_user_by_api_key,
    get_user_by_id,
    is_2fa_enabled,
    get_2fa_secret,
    get_2fa_backup_codes,
    set_2fa_backup_codes,
)
from security.totp_manager import TOTPManager, verify_totp

logger = logging.getLogger(__name__)

# In-memory blacklist for revoked refresh tokens (in production, use Redis)
_token_blacklist: Dict[str, float] = {}

# In-memory store for temporary 2FA tokens: temp_token -> {user_id, api_key, expires_at}
_temp_2fa_tokens: Dict[str, Dict[str, Any]] = {}

# Global TOTP manager instance
_totp_manager = TOTPManager()


def set_jwt_auth(auth: JWTAuthMiddleware):
    """Set the global JWT auth instance (called during app startup)."""
    set_jwt_auth_instance(auth)


def get_totp_manager() -> TOTPManager:
    """Get the global TOTP manager instance."""
    return _totp_manager


def authenticate(api_key: str, api_secret: str) -> Tuple[str, str, int]:
    """
    Authenticate using API key and secret.

    If the user has 2FA enabled, returns a temporary token instead of JWT tokens.
    The client must then call /auth/2fa/login to complete authentication.

    Args:
        api_key: API key
        api_secret: API secret

    Returns:
        Tuple of (access_token, refresh_token, expires_in_seconds)
        OR if 2FA is required: (temp_token, "2fa_required", 0)

    Raises:
        UnauthorizedException: If credentials are invalid
    """
    if not api_key or not api_secret:
        raise UnauthorizedException("Invalid API credentials")

    # Look up the user by API key
    user = get_user_by_api_key(api_key)
    if not user:
        raise UnauthorizedException("Invalid API credentials")

    # Verify API secret
    if user.get("api_secret") != api_secret:
        raise UnauthorizedException("Invalid API credentials")

    # Check if user is active
    if not user.get("is_active", False):
        raise UnauthorizedException("Account is disabled")

    # Check if 2FA is enabled
    if is_2fa_enabled(user["user_id"]):
        # Generate a temporary token for 2FA verification
        temp_token = str(uuid.uuid4())
        _temp_2fa_tokens[temp_token] = {
            "user_id": user["user_id"],
            "api_key": api_key,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "expires_at": (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
        }
        logger.info(f"2FA required for user: user_id={user['user_id'][:8]}...")
        return temp_token, "2fa_required", 300  # 5 min expiry for temp token

    # Create JWT tokens with role and permissions
    auth = get_jwt_auth_instance()

    # Get user's role and build permissions for the token
    from api.services.user_service import get_user_by_id
    user = get_user_by_api_key(api_key)
    user_role = user.get("role", "viewer") if user else "viewer"

    token_data = {
        "sub": "trader",
        "api_key": api_key,
        "role": user_role,
    }
    access_token = auth.create_access_token(token_data)
    refresh_token = auth.create_refresh_token(token_data)

    expires_in = api_config.jwt_access_expire_minutes * 60

    logger.info(f"User authenticated: api_key={api_key[:8]}..., role={user_role}")
    return access_token, refresh_token, expires_in


def verify_2fa_and_issue_tokens(temp_token: str, code: str) -> Tuple[str, str, int]:
    """
    Verify a 2FA code and issue JWT tokens.

    Args:
        temp_token: Temporary token from initial authentication
        code: TOTP code or backup code

    Returns:
        Tuple of (access_token, refresh_token, expires_in_seconds)

    Raises:
        UnauthorizedException: If temp token is invalid/expired or code is wrong
    """
    # Validate temp token
    token_data = _temp_2fa_tokens.get(temp_token)
    if not token_data:
        raise UnauthorizedException("Invalid or expired temporary token")

    # Check expiry
    expires_at = datetime.fromisoformat(token_data["expires_at"])
    if datetime.now(timezone.utc) > expires_at:
        _temp_2fa_tokens.pop(temp_token, None)
        raise UnauthorizedException("Temporary token has expired")

    user_id = token_data["user_id"]
    api_key = token_data["api_key"]

    # Get the user's TOTP secret
    secret = get_2fa_secret(user_id)
    if not secret:
        _temp_2fa_tokens.pop(temp_token, None)
        raise UnauthorizedException("2FA not properly configured")

    # Try TOTP code first
    if verify_totp(secret, code):
        # Valid TOTP code - issue tokens
        _temp_2fa_tokens.pop(temp_token, None)
        auth = get_jwt_auth_instance()
        from api.services.user_service import get_user_by_id
        user = get_user_by_id(user_id)
        user_role = user.get("role", "viewer") if user else "viewer"
        token_data_jwt = {"sub": "trader", "api_key": api_key, "role": user_role}
        access_token = auth.create_access_token(token_data_jwt)
        refresh_token = auth.create_refresh_token(token_data_jwt)
        expires_in = api_config.jwt_access_expire_minutes * 60
        logger.info(f"2FA verified for user: user_id={user_id[:8]}...")
        return access_token, refresh_token, expires_in
    # Try backup code
    backup_codes = get_2fa_backup_codes(user_id)
    code_upper = code.strip().upper()
    if code_upper in backup_codes:
        # Valid backup code - remove it (one-time use) and issue tokens
        updated_codes = [c for c in backup_codes if c != code_upper]
        set_2fa_backup_codes(user_id, updated_codes)
        _temp_2fa_tokens.pop(temp_token, None)
        auth = get_jwt_auth_instance()
        from api.services.user_service import get_user_by_id
        user = get_user_by_id(user_id)
        user_role = user.get("role", "viewer") if user else "viewer"
        token_data_jwt = {"sub": "trader", "api_key": api_key, "role": user_role}
        access_token = auth.create_access_token(token_data_jwt)
        refresh_token = auth.create_refresh_token(token_data_jwt)
        expires_in = api_config.jwt_access_expire_minutes * 60
        logger.info(f"2FA backup code used for user: user_id={user_id[:8]}...")
        return access_token, refresh_token, expires_in

    # Invalid code
    raise UnauthorizedException("Invalid 2FA code")


def refresh_access_token(refresh_token: str) -> Tuple[str, str, int]:
    """
    Refresh an access token using a valid refresh token.

    Args:
        refresh_token: Valid refresh token

    Returns:
        Tuple of (new_access_token, new_refresh_token, expires_in_seconds)

    Raises:
        UnauthorizedException: If refresh token is invalid or revoked
    """
    auth = get_jwt_auth_instance()

    # Check blacklist
    if refresh_token in _token_blacklist:
        raise UnauthorizedException("Refresh token has been revoked")

    # Decode the refresh token
    payload = auth.decode_token(refresh_token)
    if payload is None:
        raise UnauthorizedException("Invalid or expired refresh token")

    if payload.get("type") != "refresh":
        raise UnauthorizedException("Token is not a refresh token")

    # Issue new tokens (preserve role from original token)
    token_data = {
        "sub": payload.get("sub", "trader"),
        "api_key": payload.get("api_key", ""),
        "role": payload.get("role", "viewer"),
    }
    new_access = auth.create_access_token(token_data)
    new_refresh = auth.create_refresh_token(token_data)

    # Revoke old refresh token
    revoke_token(refresh_token)

    expires_in = api_config.jwt_access_expire_minutes * 60

    return new_access, new_refresh, expires_in


def revoke_token(token: str):
    """Revoke a refresh token (add to blacklist)."""
    _token_blacklist[token] = datetime.now(timezone.utc).timestamp()

    # Clean expired entries (older than refresh token expiry)
    expiry_seconds = api_config.jwt_refresh_expire_days * 86400
    cutoff = datetime.now(timezone.utc).timestamp() - expiry_seconds
    expired = [k for k, v in _token_blacklist.items() if v < cutoff]
    for k in expired:
        _token_blacklist.pop(k, None)


def get_user_info(api_key: str) -> Dict[str, Any]:
    """
    Get user information for an authenticated API key.

    Args:
        api_key: The authenticated API key

    Returns:
        Dict with user info including role and effective permissions
    """
    from api.services.rbac_service import Role, get_rbac_service
    from api.services.user_service import get_user_by_api_key

    user = get_user_by_api_key(api_key)
    if not user:
        return {
            "username": "trader",
            "api_key": api_key,
            "role": "viewer",
            "permissions": ["read"],
            "expires_at": None,
        }

    user_role = user.get("role", "viewer")
    custom_perms = user.get("custom_permissions", [])
    denied_perms = user.get("denied_permissions", [])

    rbac = get_rbac_service()
    try:
        role_enum = Role(user_role)
    except ValueError:
        role_enum = Role.VIEWER

    user_perms = rbac.build_user_permissions(
        user_id=user["user_id"],
        role=role_enum,
        custom_permissions=custom_perms,
        denied_permissions=denied_perms,
    )

    # Calculate token expiry based on config
    from api.config import api_config
    expires_at = (datetime.now(timezone.utc) + timedelta(minutes=api_config.jwt_access_expire_minutes)).isoformat()

    return {
        "username": user.get("full_name", "trader"),
        "api_key": api_key,
        "role": user_role,
        "permissions": sorted(p.value for p in user_perms.permissions),
        "expires_at": expires_at,
    }
