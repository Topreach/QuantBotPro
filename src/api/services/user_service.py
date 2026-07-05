"""
User Service
============
Manages user registration, profiles, and account management.
Persists user data to a JSON file so accounts survive server restarts.
"""

import hashlib
import json
import logging
import os
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from api.middleware import UnauthorizedException

logger = logging.getLogger(__name__)

# Path to persistent user data file
_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..", "data")
_USERS_FILE = os.path.join(_DATA_DIR, "users.json")

# In-memory user store: user_id -> user_data
_users: Dict[str, Dict[str, Any]] = {}

# Email -> user_id lookup
_email_index: Dict[str, str] = {}

# API key -> user_id lookup
_api_key_index: Dict[str, str] = {}

# Key Manager for encrypting exchange credentials
_key_manager: Any = None

# Paper Trading Manager (set at app startup)
_paper_trading_manager: Any = None


def set_key_manager(km: Any):
    """Set the global key manager instance."""
    global _key_manager
    _key_manager = km


def set_paper_trading_manager(ptm: Any):
    """Set the global paper trading manager instance."""
    global _paper_trading_manager
    _paper_trading_manager = ptm


def get_paper_trading_manager() -> Any:
    """Get the global paper trading manager instance."""
    return _paper_trading_manager


def _ensure_data_dir() -> None:
    """Create the data directory if it doesn't exist."""
    os.makedirs(_DATA_DIR, exist_ok=True)


def _save_users() -> None:
    """Persist all user data to JSON file."""
    _ensure_data_dir()
    data = {
        "users": _users,
        "email_index": _email_index,
        "api_key_index": _api_key_index,
    }
    try:
        with open(_USERS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)
    except Exception as e:
        logger.error(f"Failed to save users: {e}")


def _load_users() -> None:
    """Load user data from JSON file into memory."""
    if not os.path.exists(_USERS_FILE):
        logger.info("No existing user data file found, starting fresh.")
        return
    try:
        with open(_USERS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        _users.clear()
        _users.update(data.get("users", {}))
        _email_index.clear()
        _email_index.update(data.get("email_index", {}))
        _api_key_index.clear()
        _api_key_index.update(data.get("api_key_index", {}))
        logger.info(f"Loaded {len(_users)} user(s) from {_USERS_FILE}")
    except Exception as e:
        logger.error(f"Failed to load users: {e}")


# Load persisted data on module import
_load_users()


def _ensure_paper_account(user_id: str) -> None:
    """
    Auto-create a paper trading account for a newly registered user.

    This is called automatically during registration when paper trading
    is enabled. Provides each user with virtual capital to test the
    system before committing real money.
    """
    manager = _paper_trading_manager
    if manager is None:
        return

    try:
        account = manager.get_or_create_account(user_id)
        logger.info(
            "Paper trading account ensured for user %s (balance=%.2f)",
            user_id, account.balance,
        )
    except Exception as e:
        logger.warning(f"Failed to create paper account for {user_id}: {e}")


def _validate_email(email: str) -> bool:
    """Basic email format validation."""
    pattern = r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
    return bool(re.match(pattern, email))


def _validate_password(password: str) -> Optional[str]:
    """Validate password strength. Returns error message or None."""
    if len(password) < 8:
        return "Password must be at least 8 characters"
    if not re.search(r"[A-Z]", password):
        return "Password must contain at least one uppercase letter"
    if not re.search(r"[a-z]", password):
        return "Password must contain at least one lowercase letter"
    if not re.search(r"\d", password):
        return "Password must contain at least one digit"
    return None


def register_user(
    email: str,
    password: str,
    full_name: str,
    company: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Register a new user account.

    Args:
        email: User's email address
        password: User's password (will be hashed in production)
        full_name: User's full name
        company: Optional company name

    Returns:
        Dict with user_id, api_key, api_secret

    Raises:
        ValueError: If email already exists or validation fails
    """
    # Validate email
    if not _validate_email(email):
        raise ValueError("Invalid email format")

    # Check for duplicate email
    if email.lower() in _email_index:
        raise ValueError("Email already registered")

    # Validate password
    pw_error = _validate_password(password)
    if pw_error:
        raise ValueError(pw_error)

    # Generate IDs
    user_id = str(uuid.uuid4())
    api_key = f"qb_{uuid.uuid4().hex[:24]}"
    api_secret = uuid.uuid4().hex[:32]

    now = datetime.now(timezone.utc).isoformat()

    # Hash the password using SHA-256 with salt
    salt = uuid.uuid4().hex[:16]
    password_hash = hashlib.sha256((salt + password).encode()).hexdigest()

    user_data = {
        "user_id": user_id,
        "email": email.lower(),
        "full_name": full_name,
        "company": company or "",
        "password_hash": password_hash,
        "password_salt": salt,
        "api_key": api_key,
        "api_secret": api_secret,
        "plan": "free",
        "role": "viewer",  # Default RBAC role
        "custom_permissions": [],  # Additional permissions beyond role
        "denied_permissions": [],  # Explicitly denied permissions
        "created_at": now,
        "updated_at": now,
        "email_verified": False,
        "is_active": True,
        "settings": {
            "notifications": True,
            "theme": "dark",
            "timezone": "UTC",
        },
        "exchange_connections": [],
        "balance": 0.0,
        "total_deposits": 0.0,
        "total_withdrawals": 0.0,
        # 2FA fields
        "totp_secret": None,
        "totp_enabled": False,
        "totp_enabled_at": None,
        "totp_backup_codes": [],
        "totp_setup_completed": False,
    }

    _users[user_id] = user_data
    _email_index[email.lower()] = user_id
    _api_key_index[api_key] = user_id
    _save_users()

    # Auto-create paper trading account if enabled
    _ensure_paper_account(user_id)

    logger.info(f"User registered: user_id={user_id}, email={email}")

    return {
        "user_id": user_id,
        "api_key": api_key,
        "api_secret": api_secret,
        "message": "Account created successfully. Save your API credentials — they won't be shown again.",
    }


def authenticate_user(email: str, password: str) -> Optional[Dict[str, Any]]:
    """
    Authenticate a user by email and password.

    Args:
        email: User's email
        password: User's password

    Returns:
        User data dict or None if authentication fails
    """
    user_id = _email_index.get(email.lower())
    if not user_id:
        return None

    user = _users.get(user_id)
    if not user or not user.get("is_active", False):
        return None

    # Verify password against stored hash
    stored_hash = user.get("password_hash")
    stored_salt = user.get("password_salt")
    if stored_hash and stored_salt:
        computed_hash = hashlib.sha256((stored_salt + password).encode()).hexdigest()
        if computed_hash != stored_hash:
            return None
    elif user.get("password") is not None:
        # Legacy plaintext password fallback
        if user.get("password") != password:
            return None
    else:
        return None

    return user


def get_user_by_api_key(api_key: str) -> Optional[Dict[str, Any]]:
    """Look up a user by their API key."""
    user_id = _api_key_index.get(api_key)
    if not user_id:
        return None
    return _users.get(user_id)


def get_user_by_id(user_id: str) -> Optional[Dict[str, Any]]:
    """Look up a user by their user ID."""
    return _users.get(user_id)


def get_user_profile(user_id: str) -> Optional[Dict[str, Any]]:
    """Get a user's public profile information."""
    user = _users.get(user_id)
    if not user:
        return None
    return {
        "user_id": user["user_id"],
        "full_name": user["full_name"],
        "email": user["email"],
        "company": user["company"],
        "plan": user["plan"],
        "created_at": user["created_at"],
        "email_verified": user["email_verified"],
    }


def update_user_profile(
    user_id: str,
    updates: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """
    Update a user's profile.

    Args:
        user_id: User ID
        updates: Dict of fields to update (full_name, company, settings)

    Returns:
        Updated user data or None if user not found
    """
    user = _users.get(user_id)
    if not user:
        return None

    allowed_fields = {"full_name", "company", "settings"}
    for field, value in updates.items():
        if field in allowed_fields:
            user[field] = value

    user["updated_at"] = datetime.now(timezone.utc).isoformat()
    _save_users()
    return user


def seed_demo_user() -> Dict[str, Any]:
    """
    Seed a demo user account if no users exist.
    This ensures there's always a login available after server restart.

    Returns:
        The demo user's credentials dict, or None if users already exist.
    """
    if _users:
        logger.info("Users already exist, skipping demo seed.")
        return None

    demo_email = "demo@example.com"
    demo_password = "Demo1234"
    demo_name = "Demo Trader"

    user_id = str(uuid.uuid4())[:8]
    api_key = f"qb_{uuid.uuid4().hex[:24]}"
    api_secret = uuid.uuid4().hex[:32]
    now = datetime.now(timezone.utc).isoformat()

    # Hash demo password
    demo_salt = uuid.uuid4().hex[:16]
    demo_hash = hashlib.sha256((demo_salt + demo_password).encode()).hexdigest()

    user_data = {
        "user_id": user_id,
        "email": demo_email,
        "full_name": demo_name,
        "company": "Demo Corp",
        "password_hash": demo_hash,
        "password_salt": demo_salt,
        "api_key": api_key,
        "api_secret": api_secret,
        "plan": "pro",
        "created_at": now,
        "updated_at": now,
        "email_verified": True,
        "is_active": True,
        "settings": {
            "notifications": True,
            "theme": "dark",
            "timezone": "UTC",
        },
        "exchange_connections": [],
        "balance": 10000.0,
        "total_deposits": 10000.0,
        "total_withdrawals": 0.0,
        # 2FA fields
        "totp_secret": None,
        "totp_enabled": False,
        "totp_enabled_at": None,
        "totp_backup_codes": [],
        "totp_setup_completed": False,
    }

    _users[user_id] = user_data
    _email_index[demo_email] = user_id
    _api_key_index[api_key] = user_id
    _save_users()

    logger.info(f"Demo user seeded: email={demo_email}, password={demo_password}")
    return {
        "user_id": user_id,
        "email": demo_email,
        "password": demo_password,
        "api_key": api_key,
        "api_secret": api_secret,
    }


def update_user_settings(
    user_id: str,
    settings: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Update user settings (notifications, theme, timezone)."""
    user = _users.get(user_id)
    if not user:
        return None

    allowed_settings = {"notifications", "theme", "timezone"}
    for key, value in settings.items():
        if key in allowed_settings:
            user["settings"][key] = value

    user["updated_at"] = datetime.now(timezone.utc).isoformat()
    _save_users()
    return user["settings"]


def change_password(
    user_id: str,
    current_password: str,
    new_password: str,
) -> bool:
    """Change a user's password."""
    user = _users.get(user_id)
    if not user:
        return False

    # Verify current password against stored hash
    stored_hash = user.get("password_hash")
    stored_salt = user.get("password_salt")
    if stored_hash and stored_salt:
        computed_hash = hashlib.sha256((stored_salt + current_password).encode()).hexdigest()
        if computed_hash != stored_hash:
            return False
    elif user.get("password") is not None:
        # Legacy plaintext fallback
        if user.get("password") != current_password:
            return False
    else:
        return False

    pw_error = _validate_password(new_password)
    if pw_error:
        raise ValueError(pw_error)

    # Hash new password
    new_salt = uuid.uuid4().hex[:16]
    new_hash = hashlib.sha256((new_salt + new_password).encode()).hexdigest()
    user["password_hash"] = new_hash
    user["password_salt"] = new_salt
    # Remove legacy plaintext field if present
    user.pop("password", None)
    user["updated_at"] = datetime.now(timezone.utc).isoformat()
    _save_users()
    return True


def add_exchange_connection(
    user_id: str,
    exchange: str,
    api_key: str,
    api_secret: str,
    label: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Add an exchange API connection for a user."""
    user = _users.get(user_id)
    if not user:
        return None

    # Encrypt keys if KeyManager is available
    api_key_stored = api_key
    api_secret_stored = api_secret
    nonce = None
    is_encrypted = False

    if _key_manager and hasattr(_key_manager, 'encrypt_data'):
        keys_to_encrypt = {"api_key": api_key, "api_secret": api_secret}
        try:
            encrypted = _key_manager.encrypt_data(keys_to_encrypt)
            api_key_stored = encrypted.get("api_key")
            api_secret_stored = encrypted.get("api_secret")
            nonce = encrypted.get("_nonce")
            is_encrypted = "_nonce" in encrypted
        except Exception as e:
            logger.error(f"Failed to encrypt exchange keys: {e}")

    connection = {
        "id": str(uuid.uuid4())[:8],
        "exchange": exchange,
        "api_key": api_key_stored,
        "api_secret": api_secret_stored,
        "nonce": nonce,
        "is_encrypted": is_encrypted,
        "label": label or f"{exchange} Account",
        "connected_at": datetime.now(timezone.utc).isoformat(),
        "is_active": True,
        "balance": 0.0,
    }

    user["exchange_connections"].append(connection)
    user["updated_at"] = datetime.now(timezone.utc).isoformat()
    _save_users()
    return connection


def remove_exchange_connection(user_id: str, connection_id: str) -> bool:
    """Remove an exchange connection."""
    user = _users.get(user_id)
    if not user:
        return False

    before = len(user["exchange_connections"])
    user["exchange_connections"] = [
        c for c in user["exchange_connections"] if c["id"] != connection_id
    ]
    removed = before - len(user["exchange_connections"])
    if removed:
        user["updated_at"] = datetime.now(timezone.utc).isoformat()
        _save_users()
    return removed > 0


def get_exchange_connections(user_id: str) -> List[Dict[str, Any]]:
    """Get all exchange connections for a user."""
    user = _users.get(user_id)
    if not user:
        return []

    connections = user.get("exchange_connections", [])

    # Decrypt keys if KeyManager is available
    if _key_manager and hasattr(_key_manager, 'decrypt_data'):
        decrypted_connections = []
        for conn in connections:
            if conn.get("is_encrypted") and conn.get("nonce"):
                new_conn = conn.copy()
                try:
                    encrypted_data = {
                        "api_key": conn["api_key"],
                        "api_secret": conn["api_secret"],
                        "_nonce": conn["nonce"],
                    }
                    if "passphrase" in conn and conn["passphrase"]:
                        encrypted_data["passphrase"] = conn["passphrase"]

                    decrypted = _key_manager.decrypt_data(encrypted_data)
                    new_conn["api_key"] = decrypted.get("api_key")
                    new_conn["api_secret"] = decrypted.get("api_secret")
                    if "passphrase" in decrypted:
                        new_conn["passphrase"] = decrypted.get("passphrase")
                except Exception as e:
                    logger.error(f"Failed to decrypt exchange keys for {conn.get('id')}: {e}")
                decrypted_connections.append(new_conn)
            else:
                decrypted_connections.append(conn)
        return decrypted_connections

    return connections


def update_balance(user_id: str, amount: float, transaction_type: str = "deposit") -> Optional[float]:
    """
    Update user's balance (deposit or withdrawal).

    Args:
        user_id: User ID
        amount: Amount to add (positive) or subtract (negative)
        transaction_type: "deposit" or "withdrawal"

    Returns:
        New balance or None if user not found
    """
    user = _users.get(user_id)
    if not user:
        return None

    if transaction_type == "deposit":
        user["balance"] += amount
        user["total_deposits"] += amount
    elif transaction_type == "withdrawal":
        if user["balance"] < amount:
            raise ValueError("Insufficient balance")
        user["balance"] -= amount
        user["total_withdrawals"] += amount

    user["updated_at"] = datetime.now(timezone.utc).isoformat()
    _save_users()
    return user["balance"]


def get_all_users() -> List[Dict[str, Any]]:
    """Get all registered users (admin function)."""
    return [
        {
            "user_id": u["user_id"],
            "email": u["email"],
            "full_name": u["full_name"],
            "plan": u["plan"],
            "role": u.get("role", "viewer"),
            "created_at": u["created_at"],
            "is_active": u["is_active"],
            "balance": u["balance"],
            "exchange_count": len(u.get("exchange_connections", [])),
        }
        for u in _users.values()
    ]


def admin_update_user(user_id: str, updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Admin: update any user field."""
    user = _users.get(user_id)
    if not user:
        return None

    allowed = {"plan", "is_active", "email_verified", "role", "custom_permissions", "denied_permissions", "password_hash", "password_salt"}
    for field, value in updates.items():
        if field in allowed:
            user[field] = value

    user["updated_at"] = datetime.now(timezone.utc).isoformat()
    _save_users()
    return user


# ============================================================
# RBAC Service Functions
# ============================================================


def get_user_role(user_id: str) -> Optional[str]:
    """Get the RBAC role for a user."""
    user = _users.get(user_id)
    if not user:
        return None
    return user.get("role", "viewer")


def set_user_role(user_id: str, role: str) -> bool:
    """Set the RBAC role for a user."""
    user = _users.get(user_id)
    if not user:
        return False
    user["role"] = role
    user["updated_at"] = datetime.now(timezone.utc).isoformat()
    _save_users()
    return True


def get_user_custom_permissions(user_id: str) -> List[str]:
    """Get custom permissions for a user."""
    user = _users.get(user_id)
    if not user:
        return []
    return user.get("custom_permissions", [])


def set_user_custom_permissions(user_id: str, permissions: List[str]) -> bool:
    """Set custom permissions for a user."""
    user = _users.get(user_id)
    if not user:
        return False
    user["custom_permissions"] = permissions
    user["updated_at"] = datetime.now(timezone.utc).isoformat()
    _save_users()
    return True


def get_user_denied_permissions(user_id: str) -> List[str]:
    """Get explicitly denied permissions for a user."""
    user = _users.get(user_id)
    if not user:
        return []
    return user.get("denied_permissions", [])


def set_user_denied_permissions(user_id: str, permissions: List[str]) -> bool:
    """Set explicitly denied permissions for a user."""
    user = _users.get(user_id)
    if not user:
        return False
    user["denied_permissions"] = permissions
    user["updated_at"] = datetime.now(timezone.utc).isoformat()
    _save_users()
    return True


# ============================================================
# 2FA / MFA Service Functions
# ============================================================


def get_2fa_status(user_id: str) -> Dict[str, Any]:
    """
    Get the 2FA status for a user.

    Args:
        user_id: User ID

    Returns:
        Dict with enabled, setup_completed, enabled_at fields
    """
    user = _users.get(user_id)
    if not user:
        return {"enabled": False, "setup_completed": False, "enabled_at": None}

    return {
        "enabled": user.get("totp_enabled", False),
        "setup_completed": user.get("totp_setup_completed", False),
        "enabled_at": user.get("totp_enabled_at", None),
    }


def set_2fa_secret(user_id: str, secret: str, backup_codes: list) -> bool:
    """
    Store the TOTP secret and backup codes for a user (setup phase).

    Args:
        user_id: User ID
        secret: Base32-encoded TOTP secret
        backup_codes: List of one-time backup codes

    Returns:
        True if successful, False if user not found
    """
    user = _users.get(user_id)
    if not user:
        return False

    user["totp_secret"] = secret
    user["totp_backup_codes"] = backup_codes
    user["totp_setup_completed"] = False
    user["totp_enabled"] = False
    user["updated_at"] = datetime.now(timezone.utc).isoformat()
    _save_users()
    return True


def enable_2fa(user_id: str) -> bool:
    """
    Mark 2FA as enabled for a user (after successful verification).

    Args:
        user_id: User ID

    Returns:
        True if successful, False if user not found
    """
    user = _users.get(user_id)
    if not user:
        return False

    user["totp_enabled"] = True
    user["totp_setup_completed"] = True
    user["totp_enabled_at"] = datetime.now(timezone.utc).isoformat()
    user["updated_at"] = datetime.now(timezone.utc).isoformat()
    _save_users()
    return True


def disable_2fa(user_id: str) -> bool:
    """
    Disable 2FA for a user and clear sensitive data.

    Args:
        user_id: User ID

    Returns:
        True if successful, False if user not found
    """
    user = _users.get(user_id)
    if not user:
        return False

    user["totp_secret"] = None
    user["totp_enabled"] = False
    user["totp_enabled_at"] = None
    user["totp_backup_codes"] = []
    user["totp_setup_completed"] = False
    user["updated_at"] = datetime.now(timezone.utc).isoformat()
    _save_users()
    return True


def get_2fa_secret(user_id: str) -> Optional[str]:
    """
    Get the TOTP secret for a user.

    Args:
        user_id: User ID

    Returns:
        Base32 secret string or None if not found
    """
    user = _users.get(user_id)
    if not user:
        return None
    return user.get("totp_secret")


def get_2fa_backup_codes(user_id: str) -> list:
    """
    Get the backup codes for a user.

    Args:
        user_id: User ID

    Returns:
        List of backup code strings
    """
    user = _users.get(user_id)
    if not user:
        return []
    return user.get("totp_backup_codes", [])


def set_2fa_backup_codes(user_id: str, codes: list) -> bool:
    """
    Update the backup codes for a user (e.g., after using one).

    Args:
        user_id: User ID
        codes: Updated list of backup codes

    Returns:
        True if successful, False if user not found
    """
    user = _users.get(user_id)
    if not user:
        return False

    user["totp_backup_codes"] = codes
    user["updated_at"] = datetime.now(timezone.utc).isoformat()
    _save_users()
    return True


def is_2fa_enabled(user_id: str) -> bool:
    """
    Check if 2FA is enabled for a user.

    Args:
        user_id: User ID

    Returns:
        True if 2FA is enabled, False otherwise
    """
    user = _users.get(user_id)
    if not user:
        return False
    return user.get("totp_enabled", False) is True
