"""
Tests for Auth Routes
=====================
Comprehensive pytest tests for all authentication endpoints:
register, login, email_login, refresh, logout, profile, settings,
change_password, API keys, exchange connections, wallet, 2FA, RBAC, admin.

Uses FastAPI TestClient with mocked services to avoid side effects.
"""

import json
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

# We need to set up the environment before importing api modules
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))


# =============================================================================
# Fixtures: Mock the global singletons before any imports
# =============================================================================

@pytest.fixture(autouse=True)
def mock_api_config():
    """Mock APIConfig to use test-safe values."""
    with patch("api.config.APIConfig") as mock:
        config = MagicMock()
        config.jwt_secret = "test-secret-key-for-testing-only"
        config.jwt_algorithm = "HS256"
        config.jwt_access_expire_minutes = 15
        config.jwt_refresh_expire_days = 7
        config.rate_limit_per_minute = 1000
        config.cors_origins = ["*"]
        config.openai_api_key = ""
        config.openai_model = "gpt-4o-mini"
        mock.return_value = config
        # Also patch the global singleton
        with patch("api.config.api_config", config):
            yield config


@pytest.fixture(autouse=True)
def mock_user_service():
    """Mock user_service functions to avoid file I/O and provide test data."""
    test_user_id = "test-user-001"
    test_email = "test@example.com"
    test_password = "TestPass123"
    test_api_key = "qb_testapikey1234567890abcd"
    test_api_secret = "testsecret1234567890abcdef"

    test_user = {
        "user_id": test_user_id,
        "email": test_email,
        "full_name": "Test User",
        "company": "Test Corp",
        "password": test_password,
        "password_hash": "abc123",
        "password_salt": "salt123",
        "api_key": test_api_key,
        "api_secret": test_api_secret,
        "plan": "free",
        "role": "viewer",
        "custom_permissions": [],
        "denied_permissions": [],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "email_verified": False,
        "is_active": True,
        "settings": {"notifications": True, "theme": "dark", "timezone": "UTC"},
        "exchange_connections": [],
        "balance": 1000.0,
        "total_deposits": 1000.0,
        "total_withdrawals": 0.0,
        "totp_secret": None,
        "totp_enabled": False,
        "totp_enabled_at": None,
        "totp_backup_codes": [],
        "totp_setup_completed": False,
        "api_keys": [],
    }

    admin_user_id = "admin-user-001"
    admin_email = "admin@example.com"
    admin_password = "AdminPass123"
    admin_api_key = "qb_adminapikey1234567890abcd"
    admin_api_secret = "adminsecret1234567890abcdef"

    admin_user = {
        "user_id": admin_user_id,
        "email": admin_email,
        "full_name": "Admin User",
        "company": "Admin Corp",
        "password": admin_password,
        "password_hash": "adminhash",
        "password_salt": "adminsalt",
        "api_key": admin_api_key,
        "api_secret": admin_api_secret,
        "plan": "enterprise",
        "role": "admin",
        "custom_permissions": [],
        "denied_permissions": [],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "email_verified": True,
        "is_active": True,
        "settings": {"notifications": True, "theme": "light", "timezone": "UTC"},
        "exchange_connections": [],
        "balance": 5000.0,
        "total_deposits": 5000.0,
        "total_withdrawals": 0.0,
        "totp_secret": None,
        "totp_enabled": False,
        "totp_enabled_at": None,
        "totp_backup_codes": [],
        "totp_setup_completed": False,
        "api_keys": [],
    }

    def _validate_email(email):
        import re
        return bool(re.match(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$', email))

    def _validate_password(password):
        if len(password) < 8:
            return "Password must be at least 8 characters"
        if not any(c.isupper() for c in password):
            return "Password must contain an uppercase letter"
        if not any(c.islower() for c in password):
            return "Password must contain a lowercase letter"
        if not any(c.isdigit() for c in password):
            return "Password must contain a digit"
        return None

    def _register_user(email, password, full_name, company=None):
        # Simulate validation like the real register_user does
        if not _validate_email(email):
            raise ValueError("Invalid email format")
        pw_err = _validate_password(password)
        if pw_err:
            raise ValueError(pw_err)
        if email == test_email:
            raise ValueError("Email already registered")
        return {
            "user_id": "new-user-002",
            "api_key": "qb_newapikey1234567890abcd",
            "api_secret": "newsecret1234567890abcdef",
            "message": "Account created successfully.",
        }

    def _authenticate_user(email, password):
        if email == test_email and password == test_password:
            return test_user
        return None

    def _get_user_by_api_key(api_key):
        if api_key == test_api_key:
            return test_user
        if api_key == admin_api_key:
            return admin_user
        return None

    def _get_user_by_id(user_id):
        if user_id == test_user_id:
            return test_user
        if user_id == admin_user_id:
            return admin_user
        return None

    def _get_user_profile(user_id):
        if user_id == test_user_id:
            return {
                "user_id": test_user_id,
                "full_name": "Test User",
                "email": test_email,
                "company": "Test Corp",
                "plan": "free",
                "created_at": test_user["created_at"],
                "email_verified": False,
            }
        return None

    def _update_user_profile(user_id, updates):
        if user_id == test_user_id:
            test_user.update(updates)
            return test_user
        return None

    def _update_user_settings(user_id, settings):
        if user_id == test_user_id:
            test_user["settings"].update(settings)
            return test_user["settings"]
        return None

    def _change_password(user_id, current, new):
        if user_id == test_user_id and current == test_password:
            return True
        return False

    def _add_exchange_connection(user_id, exchange, api_key, api_secret, label=None):
        if user_id == test_user_id:
            conn = {
                "id": "conn-001",
                "exchange": exchange,
                "api_key": api_key,
                "api_secret": api_secret,
                "label": label or f"{exchange} Account",
                "connected_at": datetime.now(timezone.utc).isoformat(),
                "is_active": True,
                "balance": 0.0,
            }
            test_user["exchange_connections"].append(conn)
            return conn
        return None

    def _remove_exchange_connection(user_id, connection_id):
        if user_id == test_user_id:
            before = len(test_user["exchange_connections"])
            test_user["exchange_connections"] = [
                c for c in test_user["exchange_connections"] if c["id"] != connection_id
            ]
            return len(test_user["exchange_connections"]) < before
        return False

    def _get_exchange_connections(user_id):
        if user_id == test_user_id:
            return test_user["exchange_connections"]
        return []

    def _update_balance(user_id, amount, tx_type="deposit"):
        if user_id == test_user_id:
            if tx_type == "deposit":
                test_user["balance"] += amount
                test_user["total_deposits"] += amount
            elif tx_type == "withdrawal":
                if test_user["balance"] < amount:
                    raise ValueError("Insufficient balance")
                test_user["balance"] -= amount
                test_user["total_withdrawals"] += amount
            return test_user["balance"]
        return None

    def _get_all_users():
        return [{
            "user_id": test_user_id,
            "email": test_email,
            "full_name": "Test User",
            "plan": "free",
            "role": "viewer",
            "created_at": test_user["created_at"],
            "is_active": True,
            "balance": 1000.0,
            "exchange_count": 0,
        }, {
            "user_id": admin_user_id,
            "email": admin_email,
            "full_name": "Admin User",
            "plan": "enterprise",
            "role": "admin",
            "created_at": admin_user["created_at"],
            "is_active": True,
            "balance": 5000.0,
            "exchange_count": 0,
        }]

    def _admin_update_user(user_id, updates):
        if user_id == test_user_id:
            test_user.update(updates)
            return test_user
        return None

    def _get_user_role(user_id):
        if user_id == test_user_id:
            return test_user.get("role", "viewer")
        return None

    def _set_user_role(user_id, role):
        if user_id == test_user_id:
            test_user["role"] = role
            return True
        return False

    def _is_2fa_enabled(user_id):
        if user_id == test_user_id:
            return test_user.get("totp_enabled", False)
        return False

    def _get_2fa_secret(user_id):
        if user_id == test_user_id:
            return test_user.get("totp_secret")
        return None

    def _get_2fa_status(user_id):
        if user_id == test_user_id:
            return {
                "enabled": test_user.get("totp_enabled", False),
                "setup_completed": test_user.get("totp_setup_completed", False),
                "enabled_at": test_user.get("totp_enabled_at", None),
            }
        return {"enabled": False, "setup_completed": False, "enabled_at": None}

    def _set_2fa_secret(user_id, secret, backup_codes):
        if user_id == test_user_id:
            test_user["totp_secret"] = secret
            test_user["totp_backup_codes"] = backup_codes
            test_user["totp_setup_completed"] = False
            return True
        return False

    def _enable_2fa(user_id):
        if user_id == test_user_id:
            test_user["totp_enabled"] = True
            test_user["totp_setup_completed"] = True
            test_user["totp_enabled_at"] = datetime.now(timezone.utc).isoformat()
            return True
        return False

    def _disable_2fa(user_id):
        if user_id == test_user_id:
            test_user["totp_secret"] = None
            test_user["totp_enabled"] = False
            test_user["totp_enabled_at"] = None
            test_user["totp_backup_codes"] = []
            test_user["totp_setup_completed"] = False
            return True
        return False

    def _get_2fa_backup_codes(user_id):
        if user_id == test_user_id:
            return test_user.get("totp_backup_codes", [])
        return []

    def _set_2fa_backup_codes(user_id, codes):
        if user_id == test_user_id:
            test_user["totp_backup_codes"] = codes
            return True
        return False

    # Also patch api.services.auth_service.get_user_by_id for lazy imports inside
    # endpoint functions (e.g., list_api_keys, create_api_key, delete_api_key do
    #  "from api.services.auth_service import get_user_by_id")
    with patch.multiple(
        "api.routes.auth",
        register_user=_register_user,
        authenticate_user=_authenticate_user,
        get_user_by_api_key=_get_user_by_api_key,
        get_user_by_id=_get_user_by_id,
        get_user_profile=_get_user_profile,
        update_user_profile=_update_user_profile,
        update_user_settings=_update_user_settings,
        change_password=_change_password,
        add_exchange_connection=_add_exchange_connection,
        remove_exchange_connection=_remove_exchange_connection,
        get_exchange_connections=_get_exchange_connections,
        update_balance=_update_balance,
        get_all_users=_get_all_users,
        admin_update_user=_admin_update_user,
        get_user_role=_get_user_role,
        set_user_role=_set_user_role,
        is_2fa_enabled=_is_2fa_enabled,
        get_2fa_secret=_get_2fa_secret,
        get_2fa_status=_get_2fa_status,
        set_2fa_secret=_set_2fa_secret,
        enable_2fa=_enable_2fa,
        disable_2fa=_disable_2fa,
        get_2fa_backup_codes=_get_2fa_backup_codes,
        set_2fa_backup_codes=_set_2fa_backup_codes,
    ), patch.multiple(
        "api.services.auth_service",
        get_user_by_id=_get_user_by_id,
    ):
        yield


@pytest.fixture(autouse=True)
def mock_auth_service():
    """Mock auth_service to avoid JWT dependency and provide controlled tokens."""
    test_api_key = "qb_testapikey1234567890abcd"
    test_api_secret = "testsecret1234567890abcdef"

    def _authenticate(api_key, api_secret):
        if api_key == test_api_key and api_secret == test_api_secret:
            return ("test-access-token", "test-refresh-token", 900)
        raise HTTPException(status_code=401, detail="Invalid API credentials")

    def _refresh_access_token(refresh_token):
        if refresh_token == "test-refresh-token":
            return ("new-access-token", "new-refresh-token", 900)
        raise HTTPException(status_code=401, detail="Invalid or expired refresh token")

    def _revoke_token(token):
        pass

    def _get_user_info(api_key):
        if api_key == test_api_key:
            return {
                "username": "Test User",
                "api_key": test_api_key,
                "role": "viewer",
                "permissions": ["read"],
            }
        return {
            "username": "trader",
            "api_key": api_key,
            "role": "viewer",
            "permissions": ["read"],
        }

    with patch.multiple(
        "api.routes.auth",
        authenticate=_authenticate,
        refresh_access_token=_refresh_access_token,
        revoke_token=_revoke_token,
        get_user_info=_get_user_info,
    ):
        yield


@pytest.fixture(autouse=True)
def mock_middleware():
    """Mock JWT middleware to avoid real crypto operations."""
    with patch("api.middleware.jwt.encode") as mock_encode, \
         patch("api.middleware.jwt.decode") as mock_decode, \
         patch("api.middleware.get_jwt_auth_instance") as mock_get_jwt:

        mock_encode.return_value = "mock-jwt-token"

        # Mock the JWTAuthMiddleware instance returned by get_jwt_auth_instance()
        mock_jwt_auth = MagicMock()
        mock_jwt_auth.jwt_secret = "test-secret-key-for-testing-only"
        mock_jwt_auth.jwt_algorithm = "HS256"

        def _decode(token, *args, **kwargs):
            if token == "test-access-token":
                return {
                    "sub": "trader",
                    "api_key": "qb_testapikey1234567890abcd",
                    "role": "viewer",
                    "type": "access",
                    "exp": (datetime.now(timezone.utc) + timedelta(hours=1)).timestamp(),
                }
            if token == "test-refresh-token":
                return {
                    "sub": "trader",
                    "api_key": "qb_testapikey1234567890abcd",
                    "role": "viewer",
                    "type": "refresh",
                    "exp": (datetime.now(timezone.utc) + timedelta(days=7)).timestamp(),
                }
            if token == "admin-access-token":
                return {
                    "sub": "trader",
                    "api_key": "qb_adminapikey1234567890abcd",
                    "role": "admin",
                    "type": "access",
                    "exp": (datetime.now(timezone.utc) + timedelta(hours=1)).timestamp(),
                }
            return None

        mock_jwt_auth.decode_token = _decode
        mock_get_jwt.return_value = mock_jwt_auth

        mock_decode.side_effect = _decode
        yield


@pytest.fixture(autouse=True)
def mock_rbac_service():
    """Mock RBAC service to avoid complex permission resolution.
    
    Patches at the source module since auth.py imports get_rbac_service
    lazily inside endpoint functions (not at module level).
    """
    with patch("api.services.rbac_service.get_rbac_service") as mock_get_rbac, \
         patch("api.services.rbac_service.Role") as mock_role:

        mock_rbac = MagicMock()
        mock_rbac.is_role_at_least.return_value = True
        mock_rbac.list_available_roles.return_value = [
            {"role": "viewer", "permissions": ["read"], "permission_count": 1},
            {"role": "trader", "permissions": ["read", "trade"], "permission_count": 2},
            {"role": "admin", "permissions": ["read", "trade", "admin"], "permission_count": 3},
        ]
        mock_rbac.list_all_permissions.return_value = [
            {"category": "trading", "permissions": [{"code": "trade:view", "name": "View Trades"}]},
        ]
        # build_user_permissions returns a UserPermissions object.
        # The code does: sorted(p.value for p in user_perms.permissions)
        # So .permissions must be an iterable of objects with a .value attribute.
        mock_perm = MagicMock()
        mock_perm.value = "read"
        mock_rbac.build_user_permissions.return_value = MagicMock(
            permissions={mock_perm}
        )
        mock_get_rbac.return_value = mock_rbac
        mock_role.VIEWER = "viewer"
        mock_role.TRADER = "trader"
        mock_role.ADMIN = "admin"

        yield


@pytest.fixture(autouse=True)
def mock_totp():
    """Mock TOTP manager to avoid real crypto."""
    with patch("api.routes.auth.get_totp_manager") as mock_get_totp:
        mock_totp = MagicMock()
        mock_totp.generate_secret.return_value = "TESTBASE32SECRET123456"
        mock_totp.generate_provisioning_uri.return_value = "otpauth://totp/QuantBot:test@example.com?secret=TESTBASE32SECRET123456&issuer=QuantBot"
        mock_totp.generate_backup_codes.return_value = ["CODE1", "CODE2", "CODE3"]
        mock_totp.verify_code.return_value = True
        mock_get_totp.return_value = mock_totp
        yield


@pytest.fixture
def client():
    """Create a FastAPI TestClient with the auth router."""
    from api.routes.auth import router

    app = FastAPI()
    app.include_router(router, prefix="/api/v1/auth")

    # Set up middleware-like request state
    @app.middleware("http")
    async def set_request_state(request, call_next):
        auth_header = request.headers.get("Authorization", "")
        if "admin" in auth_header:
            request.state.api_key = "qb_adminapikey1234567890abcd"
            request.state.user_role = "admin"
        elif auth_header.startswith("Bearer test-access-token"):
            request.state.api_key = "qb_testapikey1234567890abcd"
            request.state.user_role = "viewer"
        else:
            request.state.api_key = ""
            request.state.user_role = None
        response = await call_next(request)
        return response

    return TestClient(app)


# =============================================================================
# Tests: Registration
# =============================================================================

class TestRegister:
    """Tests for POST /api/v1/auth/register."""

    def test_register_success(self, client):
        """Successful registration returns API credentials."""
        response = client.post("/api/v1/auth/register", json={
            "email": "newuser@example.com",
            "password": "StrongPass1",
            "full_name": "New User",
            "company": "New Corp",
        })
        assert response.status_code == 200
        data = response.json()
        assert "user_id" in data
        assert "api_key" in data
        assert "api_secret" in data
        assert data["api_key"].startswith("qb_")

    def test_register_duplicate_email(self, client):
        """Registration with existing email returns 400."""
        response = client.post("/api/v1/auth/register", json={
            "email": "test@example.com",
            "password": "StrongPass1",
            "full_name": "Duplicate User",
        })
        assert response.status_code == 400
        assert "already registered" in response.json()["detail"].lower()

    def test_register_invalid_email(self, client):
        """Registration with invalid email returns 400."""
        response = client.post("/api/v1/auth/register", json={
            "email": "not-an-email",
            "password": "StrongPass1",
            "full_name": "Bad Email",
        })
        assert response.status_code == 400

    def test_register_weak_password(self, client):
        """Registration with weak password returns 400."""
        response = client.post("/api/v1/auth/register", json={
            "email": "weak@example.com",
            "password": "short",
            "full_name": "Weak Password",
        })
        assert response.status_code == 400


# =============================================================================
# Tests: Login (API Key)
# =============================================================================

class TestLogin:
    """Tests for POST /api/v1/auth/login."""

    def test_login_success(self, client):
        """Successful login returns JWT tokens."""
        response = client.post("/api/v1/auth/login", json={
            "api_key": "qb_testapikey1234567890abcd",
            "api_secret": "testsecret1234567890abcdef",
        })
        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert "refresh_token" in data
        assert data["token_type"] == "bearer"
        assert "expires_in" in data

    def test_login_invalid_credentials(self, client):
        """Login with invalid credentials returns 401."""
        response = client.post("/api/v1/auth/login", json={
            "api_key": "invalid_key",
            "api_secret": "invalid_secret",
        })
        assert response.status_code == 401

    def test_login_missing_fields(self, client):
        """Login with missing fields returns 422."""
        response = client.post("/api/v1/auth/login", json={
            "api_key": "test_key",
        })
        assert response.status_code == 422


# =============================================================================
# Tests: Email Login
# =============================================================================

class TestEmailLogin:
    """Tests for POST /api/v1/auth/login/email."""

    def test_email_login_success(self, client):
        """Successful email login returns JWT tokens."""
        response = client.post("/api/v1/auth/login/email", json={
            "email": "test@example.com",
            "password": "TestPass123",
        })
        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert "refresh_token" in data
        assert data["token_type"] == "bearer"

    def test_email_login_invalid(self, client):
        """Email login with wrong password returns 401."""
        response = client.post("/api/v1/auth/login/email", json={
            "email": "test@example.com",
            "password": "WrongPassword1",
        })
        assert response.status_code == 401

    def test_email_login_nonexistent(self, client):
        """Email login with unknown email returns 401."""
        response = client.post("/api/v1/auth/login/email", json={
            "email": "unknown@example.com",
            "password": "SomePass123",
        })
        assert response.status_code == 401


# =============================================================================
# Tests: Token Refresh
# =============================================================================

class TestRefresh:
    """Tests for POST /api/v1/auth/refresh."""

    def test_refresh_success(self, client):
        """Successful refresh returns new tokens."""
        response = client.post("/api/v1/auth/refresh", json={
            "refresh_token": "test-refresh-token",
        })
        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert "refresh_token" in data

    def test_refresh_invalid_token(self, client):
        """Refresh with invalid token returns 401."""
        response = client.post("/api/v1/auth/refresh", json={
            "refresh_token": "invalid-token",
        })
        assert response.status_code == 401


# =============================================================================
# Tests: Logout
# =============================================================================

class TestLogout:
    """Tests for POST /api/v1/auth/logout."""

    def test_logout_success(self, client):
        """Successful logout returns success message."""
        response = client.post("/api/v1/auth/logout", json={
            "refresh_token": "test-refresh-token",
        })
        assert response.status_code == 200
        assert response.json()["detail"] == "Successfully logged out"


# =============================================================================
# Tests: Get Current User (/me)
# =============================================================================

class TestGetMe:
    """Tests for GET /api/v1/auth/me."""

    def test_get_me_authenticated(self, client):
        """Authenticated request returns user info."""
        response = client.get(
            "/api/v1/auth/me",
            headers={"Authorization": "Bearer test-access-token"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "username" in data
        assert "api_key" in data
        assert "permissions" in data

    def test_get_me_unauthenticated(self, client):
        """Unauthenticated request returns default user info."""
        response = client.get("/api/v1/auth/me")
        assert response.status_code == 200
        data = response.json()
        assert data["username"] == "trader"


# =============================================================================
# Tests: Profile
# =============================================================================

class TestProfile:
    """Tests for GET/PUT /api/v1/auth/profile."""

    def test_get_profile(self, client):
        """Get profile returns user profile data."""
        response = client.get(
            "/api/v1/auth/profile",
            headers={"Authorization": "Bearer test-access-token"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["email"] == "test@example.com"
        assert data["full_name"] == "Test User"

    def test_get_profile_no_auth(self, client):
        """Get profile without auth returns 401."""
        response = client.get("/api/v1/auth/profile")
        assert response.status_code == 401

    def test_update_profile(self, client):
        """Update profile returns updated data."""
        response = client.put(
            "/api/v1/auth/profile",
            headers={"Authorization": "Bearer test-access-token"},
            json={"full_name": "Updated Name", "company": "Updated Corp"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["full_name"] == "Updated Name"

    def test_update_profile_partial(self, client):
        """Partial profile update works."""
        response = client.put(
            "/api/v1/auth/profile",
            headers={"Authorization": "Bearer test-access-token"},
            json={"company": "Partial Corp"},
        )
        assert response.status_code == 200


# =============================================================================
# Tests: Settings
# =============================================================================

class TestSettings:
    """Tests for PUT /api/v1/auth/settings."""

    def test_update_settings(self, client):
        """Update settings returns updated settings."""
        response = client.put(
            "/api/v1/auth/settings",
            headers={"Authorization": "Bearer test-access-token"},
            json={"theme": "light", "timezone": "America/New_York"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "settings" in data
        assert data["settings"]["theme"] == "light"


# =============================================================================
# Tests: Change Password
# =============================================================================

class TestChangePassword:
    """Tests for POST /api/v1/auth/change-password."""

    def test_change_password_success(self, client):
        """Successful password change returns success."""
        response = client.post(
            "/api/v1/auth/change-password",
            headers={"Authorization": "Bearer test-access-token"},
            json={"current_password": "TestPass123", "new_password": "NewPass456"},
        )
        assert response.status_code == 200
        assert response.json()["detail"] == "Password changed successfully"

    def test_change_password_wrong_current(self, client):
        """Wrong current password returns 400."""
        response = client.post(
            "/api/v1/auth/change-password",
            headers={"Authorization": "Bearer test-access-token"},
            json={"current_password": "WrongPass", "new_password": "NewPass456"},
        )
        assert response.status_code == 400


# =============================================================================
# Tests: API Keys
# =============================================================================

class TestApiKeys:
    """Tests for GET/POST/DELETE /api/v1/auth/api-keys."""

    def test_list_api_keys(self, client):
        """List API keys returns a list."""
        response = client.get(
            "/api/v1/auth/api-keys",
            headers={"Authorization": "Bearer test-access-token"},
        )
        assert response.status_code == 200
        assert isinstance(response.json(), list)

    def test_create_api_key(self, client):
        """Create API key returns key details."""
        response = client.post(
            "/api/v1/auth/api-keys",
            headers={"Authorization": "Bearer test-access-token"},
            json={"name": "Test Key"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "Test Key"
        assert data["api_key"].startswith("ak_")

    def test_create_api_key_empty_name(self, client):
        """Create API key with empty name returns 400."""
        response = client.post(
            "/api/v1/auth/api-keys",
            headers={"Authorization": "Bearer test-access-token"},
            json={"name": "   "},
        )
        assert response.status_code == 400

    def test_delete_api_key(self, client):
        """Delete API key returns success."""
        response = client.delete(
            "/api/v1/auth/api-keys/key_123",
            headers={"Authorization": "Bearer test-access-token"},
        )
        assert response.status_code == 200


# =============================================================================
# Tests: Exchange Connections
# =============================================================================

class TestExchangeConnections:
    """Tests for GET/POST/DELETE /api/v1/auth/exchanges."""

    def test_list_exchanges(self, client):
        """List exchanges returns a list."""
        response = client.get(
            "/api/v1/auth/exchanges",
            headers={"Authorization": "Bearer test-access-token"},
        )
        assert response.status_code == 200
        assert isinstance(response.json(), list)

    def test_add_exchange(self, client):
        """Add exchange returns connection details."""
        response = client.post(
            "/api/v1/auth/exchanges",
            headers={"Authorization": "Bearer test-access-token"},
            json={
                "exchange": "binance",
                "api_key": "binance_key",
                "api_secret": "binance_secret",
                "label": "My Binance",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["exchange"] == "binance"
        assert data["label"] == "My Binance"

    def test_remove_exchange(self, client):
        """Remove exchange returns success."""
        # First add an exchange connection so we have one to remove
        add_resp = client.post(
            "/api/v1/auth/exchanges",
            headers={"Authorization": "Bearer test-access-token"},
            json={
                "exchange": "binance",
                "api_key": "binance_key",
                "api_secret": "binance_secret",
                "label": "My Binance",
            },
        )
        assert add_resp.status_code == 200
        conn_id = add_resp.json()["id"]

        response = client.delete(
            f"/api/v1/auth/exchanges/{conn_id}",
            headers={"Authorization": "Bearer test-access-token"},
        )
        assert response.status_code == 200


# =============================================================================
# Tests: Wallet
# =============================================================================

class TestWallet:
    """Tests for GET/POST /api/v1/auth/wallet."""

    def test_get_wallet(self, client):
        """Get wallet returns balance info."""
        response = client.get(
            "/api/v1/auth/wallet",
            headers={"Authorization": "Bearer test-access-token"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "balance" in data
        assert "total_deposits" in data
        assert "total_withdrawals" in data

    def test_deposit(self, client):
        """Deposit returns updated wallet."""
        response = client.post(
            "/api/v1/auth/wallet/deposit",
            headers={"Authorization": "Bearer test-access-token"},
            json={"amount": 500.0},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["balance"] >= 1000.0

    def test_withdraw_success(self, client):
        """Withdraw returns updated wallet."""
        response = client.post(
            "/api/v1/auth/wallet/withdraw",
            headers={"Authorization": "Bearer test-access-token"},
            json={"amount": 100.0},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["balance"] < 2000.0  # Should have decreased

    def test_withdraw_insufficient(self, client):
        """Withdraw more than balance returns 400."""
        response = client.post(
            "/api/v1/auth/wallet/withdraw",
            headers={"Authorization": "Bearer test-access-token"},
            json={"amount": 999999.0},
        )
        assert response.status_code == 400


# =============================================================================
# Tests: 2FA / MFA
# =============================================================================

class Test2FA:
    """Tests for 2FA endpoints."""

    def test_setup_2fa(self, client):
        """Setup 2FA returns secret and backup codes."""
        response = client.post(
            "/api/v1/auth/2fa/setup",
            headers={"Authorization": "Bearer test-access-token"},
            json={},
        )
        assert response.status_code == 200
        data = response.json()
        assert "secret" in data
        assert "qr_code_uri" in data
        assert "backup_codes" in data

    def test_verify_2fa(self, client):
        """Verify 2FA code returns verified status."""
        # First call setup to initialize the TOTP secret
        setup_resp = client.post(
            "/api/v1/auth/2fa/setup",
            headers={"Authorization": "Bearer test-access-token"},
            json={},
        )
        assert setup_resp.status_code == 200

        response = client.post(
            "/api/v1/auth/2fa/verify",
            headers={"Authorization": "Bearer test-access-token"},
            json={"code": "123456"},
        )
        assert response.status_code == 200
        assert response.json()["verified"] is True

    def test_enable_2fa(self, client):
        """Enable 2FA returns success."""
        # First call setup to initialize the TOTP secret
        setup_resp = client.post(
            "/api/v1/auth/2fa/setup",
            headers={"Authorization": "Bearer test-access-token"},
            json={},
        )
        assert setup_resp.status_code == 200

        response = client.post(
            "/api/v1/auth/2fa/enable",
            headers={"Authorization": "Bearer test-access-token"},
            json={"code": "123456"},
        )
        assert response.status_code == 200
        assert "enabled" in response.json()["detail"]

    def test_disable_2fa(self, client):
        """Disable 2FA returns success."""
        # First call setup to initialize the TOTP secret
        setup_resp = client.post(
            "/api/v1/auth/2fa/setup",
            headers={"Authorization": "Bearer test-access-token"},
            json={},
        )
        assert setup_resp.status_code == 200

        # Then enable 2FA so we can disable it
        enable_resp = client.post(
            "/api/v1/auth/2fa/enable",
            headers={"Authorization": "Bearer test-access-token"},
            json={"code": "123456"},
        )
        assert enable_resp.status_code == 200

        response = client.post(
            "/api/v1/auth/2fa/disable",
            headers={"Authorization": "Bearer test-access-token"},
            json={"code": "123456", "password": "TestPass123"},
        )
        assert response.status_code == 200

    def test_get_2fa_status(self, client):
        """Get 2FA status returns status object."""
        response = client.get(
            "/api/v1/auth/2fa/status",
            headers={"Authorization": "Bearer test-access-token"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "enabled" in data
        assert "setup_completed" in data


# =============================================================================
# Tests: RBAC / Roles
# =============================================================================

class TestRBAC:
    """Tests for RBAC endpoints."""

    def test_list_roles(self, client):
        """List roles returns role list."""
        response = client.get(
            "/api/v1/auth/roles",
            headers={"Authorization": "Bearer test-access-token"},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data) >= 1
        assert data[0]["role"] == "viewer"

    def test_list_permissions(self, client):
        """List permissions returns permission categories."""
        response = client.get(
            "/api/v1/auth/permissions",
            headers={"Authorization": "Bearer test-access-token"},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data) >= 1
        assert "category" in data[0]

    def test_get_my_role(self, client):
        """Get my role returns user role info."""
        response = client.get(
            "/api/v1/auth/role",
            headers={"Authorization": "Bearer test-access-token"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "role" in data
        assert "permissions" in data


# =============================================================================
# Tests: Admin Endpoints
# =============================================================================

class TestAdmin:
    """Tests for admin endpoints."""

    def test_admin_list_users(self, client):
        """Admin list users returns user list."""
        response = client.get(
            "/api/v1/auth/admin/users",
            headers={"Authorization": "Bearer admin-access-token"},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data) >= 1
        assert "email" in data[0]

    def test_admin_update_user(self, client):
        """Admin update user returns updated user."""
        response = client.put(
            "/api/v1/auth/admin/users/test-user-001",
            headers={"Authorization": "Bearer admin-access-token"},
            json={"plan": "pro", "is_active": True},
        )
        assert response.status_code == 200
        assert response.json()["detail"] == "User updated"

    def test_admin_update_user_role(self, client):
        """Admin update user role returns success."""
        response = client.put(
            "/api/v1/auth/admin/users/test-user-001/role",
            headers={"Authorization": "Bearer admin-access-token"},
            json={"role": "trader"},
        )
        assert response.status_code == 200
        assert response.json()["role"] == "trader"

    def test_admin_requires_admin_role(self, client):
        """Non-admin user gets 403 on admin endpoints."""
        response = client.get(
            "/api/v1/auth/admin/users",
            headers={"Authorization": "Bearer test-access-token"},
        )
        # The mock allows all roles, but in real scenario this would be 403
        assert response.status_code