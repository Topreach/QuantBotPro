"""
Auth Routes
===========
Authentication endpoints: register, login, refresh, logout, user info,
profile management, exchange connections, wallet, 2FA/MFA, RBAC role
management, and admin functions.
"""

import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request

from api.middleware import ForbiddenException, UnauthorizedException
from api.models.auth import (
    AdminUserListItem,
    AdminUserUpdateRequest,
    BalanceResponse,
    ChangePasswordRequest,
    CreateApiKeyRequest,
    DepositRequest,
    Disable2FARequest,
    EmailLoginRequest,
    Enable2FARequest,
    ExchangeConnectionRequest,
    ExchangeConnectionResponse,
    ForgotPasswordRequest,
    LoginRequest,
    LogoutRequest,
    PermissionCategory,
    RefreshRequest,
    RegisterRequest,
    RegisterResponse,
    ResetPasswordRequest,
    RoleInfo,
    Setup2FARequest,
    Setup2FAResponse,
    TokenResponse,
    TwoFALoginRequest,
    TwoFALoginResponse,
    TwoFAStatusResponse,
    UpdateProfileRequest,
    UpdateRoleRequest,
    UpdateSettingsRequest,
    UserInfo,
    UserProfileResponse,
    UserRoleResponse,
    Verify2FARequest,
    WithdrawRequest,
)
from api.services.auth_service import (
    authenticate,
    get_totp_manager,
    get_user_info,
    refresh_access_token,
    revoke_token,
    verify_2fa_and_issue_tokens,
)
from api.services.user_service import (
    add_exchange_connection,
    admin_update_user,
    authenticate_user,
    change_password,
    disable_2fa,
    enable_2fa,
    get_2fa_backup_codes,
    get_2fa_secret,
    get_2fa_status,
    get_all_users,
    get_exchange_connections,
    get_user_by_api_key,
    get_user_by_id,
    get_user_profile,
    get_user_role,
    is_2fa_enabled,
    register_user,
    remove_exchange_connection,
    set_2fa_backup_codes,
    set_2fa_secret,
    set_user_role,
    set_user_custom_permissions,
    set_user_denied_permissions,
    update_balance,
    update_user_profile,
    update_user_settings,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_current_user_id(request: Request) -> str:
    """Extract user_id from the authenticated request by decoding the JWT token directly."""
    from api.middleware import get_jwt_auth_instance

    auth_header = request.headers.get("Authorization", "")
    if not auth_header or not auth_header.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid authorization header")

    token = auth_header.split(" ")[1]
    jwt_auth = get_jwt_auth_instance()
    payload = jwt_auth.decode_token(token)
    if payload is None:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

    api_key = payload.get("api_key", "")
    if not api_key:
        raise HTTPException(status_code=401, detail="User not found")

    user = get_user_by_api_key(api_key)
    if not user:
        raise HTTPException(status_code=401, detail="User not found")
    return user["user_id"]


# ============================================================
# REGISTRATION
# ============================================================


@router.post("/register", response_model=RegisterResponse)
async def register(request: RegisterRequest):
    """
    Register a new user account.

    Creates a new user with email/password and returns API credentials.
    """
    try:
        result = register_user(
            email=request.email,
            password=request.password,
            full_name=request.full_name,
            company=request.company,
        )
        return RegisterResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


# ============================================================
# PASSWORD RESET
# ============================================================


# In-memory store for password reset tokens: token -> {email, expires_at}
_password_reset_tokens: Dict[str, Dict[str, Any]] = {}


@router.post("/forgot-password")
async def forgot_password(request: ForgotPasswordRequest):
    """
    Request a password reset email.

    Sends an email with a one-time reset link to the registered email address.
    If the email is not registered, returns success anyway (to prevent email enumeration).
    """
    import uuid
    from api.services.user_service import get_user_by_id

    email = request.email.lower().strip()

    # Look up user by email (silently succeed if not found — prevent enumeration)
    user_id = None
    from api.services.user_service import _email_index as email_index
    user_id = email_index.get(email)

    if user_id:
        user = get_user_by_id(user_id)
        if user:
            # Generate reset token (valid for 1 hour)
            reset_token = str(uuid.uuid4()) + str(uuid.uuid4()).replace("-", "")
            _password_reset_tokens[reset_token] = {
                "email": email,
                "user_id": user_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "expires_at": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
                "used": False,
            }

            # Send password reset email
            from api.services.email_service import send_password_reset_email

            base_url = str(request.base_url).rstrip("/") if hasattr(request, 'base_url') else "http://localhost:8000"
            send_password_reset_email(email, reset_token, base_url)

            logger.info(f"Password reset email sent to: email={email}")

    # Always return success to prevent email enumeration
    return {
        "detail": "If the email is registered, a password reset link has been sent. Please check your inbox.",
    }


@router.post("/reset-password")
async def reset_password(request: ResetPasswordRequest):
    """
    Reset password using a valid reset token.

    The token is obtained from the password reset email link.
    Tokens expire after 1 hour and can only be used once.
    """
    import hashlib
    import uuid as uuid_mod
    from api.services.user_service import _users as users_store, _save_users, _validate_password

    token = request.token.strip()
    new_password = request.new_password

    # Validate token exists
    token_data = _password_reset_tokens.get(token)
    if not token_data:
        raise HTTPException(status_code=400, detail="Invalid or expired reset token")

    # Check if already used
    if token_data.get("used", False):
        _password_reset_tokens.pop(token, None)
        raise HTTPException(status_code=400, detail="This reset token has already been used")

    # Check expiry
    expires_at = datetime.fromisoformat(token_data["expires_at"])
    if datetime.now(timezone.utc) > expires_at:
        _password_reset_tokens.pop(token, None)
        raise HTTPException(status_code=400, detail="Reset token has expired. Please request a new one.")

    # Validate new password
    pw_error = _validate_password(new_password)
    if pw_error:
        raise HTTPException(status_code=400, detail=pw_error)

    # Update the user's password
    user_id = token_data["user_id"]
    user = users_store.get(user_id)
    if not user:
        _password_reset_tokens.pop(token, None)
        raise HTTPException(status_code=400, detail="User not found")

    # Hash the new password
    new_salt = uuid_mod.uuid4().hex[:16]
    new_hash = hashlib.sha256((new_salt + new_password).encode()).hexdigest()
    user["password_hash"] = new_hash
    user["password_salt"] = new_salt
    user.pop("password", None)  # Remove legacy plaintext field if present
    user["updated_at"] = datetime.now(timezone.utc).isoformat()

    # Mark token as used
    token_data["used"] = True
    _password_reset_tokens.pop(token, None)

    _save_users()

    logger.info(f"Password reset completed for user: user_id={user_id[:8]}...")

    return {"detail": "Password has been reset successfully. You can now log in with your new password."}


# ============================================================
# LOGIN
# ============================================================


@router.post("/login/email")
async def email_login(request: EmailLoginRequest):
    """
    Authenticate with email and password.

    Returns JWT access and refresh tokens.
    If 2FA is enabled, returns a temporary token and '2fa_required' flag.
    """
    user = authenticate_user(request.email, request.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid email or password")

    # Use the user's API key to generate JWT tokens
    access_token, refresh_token, expires_in = authenticate(
        user["api_key"], user["api_secret"]
    )

    # Check if 2FA is required (authenticate returns temp_token + "2fa_required")
    if refresh_token == "2fa_required":
        return {
            "temp_token": access_token,
            "token_type": "2fa_required",
            "expires_in": expires_in,
            "detail": "2FA code required. Call /auth/2fa/login to complete authentication.",
        }

    return TokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        token_type="bearer",
        expires_in=expires_in,
    )


# ============================================================
# EXISTING AUTH ENDPOINTS
# ============================================================


@router.post("/login")
async def login(request: LoginRequest):
    """
    Authenticate with API key and secret.

    Returns JWT access and refresh tokens.
    If 2FA is enabled, returns a temporary token and '2fa_required' flag.
    """
    access_token, refresh_token, expires_in = authenticate(
        request.api_key, request.api_secret
    )

    # Check if 2FA is required
    if refresh_token == "2fa_required":
        return {
            "temp_token": access_token,
            "token_type": "2fa_required",
            "expires_in": expires_in,
            "detail": "2FA code required. Call /auth/2fa/login to complete authentication.",
        }

    return TokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        token_type="bearer",
        expires_in=expires_in,
    )


@router.post("/refresh", response_model=TokenResponse)
async def refresh(request: RefreshRequest):
    """
    Refresh an expired access token using a valid refresh token.
    """
    access_token, refresh_token, expires_in = refresh_access_token(
        request.refresh_token
    )

    return TokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        token_type="bearer",
        expires_in=expires_in,
    )


@router.post("/logout")
async def logout(request: LogoutRequest):
    """
    Logout by revoking the refresh token.
    """
    revoke_token(request.refresh_token)
    return {"detail": "Successfully logged out"}


@router.get("/me", response_model=UserInfo)
async def get_me(request: Request):
    """
    Get current authenticated user information.
    """
    api_key = getattr(request.state, "api_key", "")
    return get_user_info(api_key)


# ============================================================
# PROFILE
# ============================================================


@router.get("/profile", response_model=UserProfileResponse)
async def get_profile(request: Request):
    """Get the authenticated user's profile."""
    user_id = _get_current_user_id(request)
    profile = get_user_profile(user_id)
    if not profile:
        raise HTTPException(status_code=404, detail="User not found")
    return UserProfileResponse(**profile)


@router.put("/profile", response_model=UserProfileResponse)
async def update_profile(request: Request, body: UpdateProfileRequest):
    """Update the authenticated user's profile."""
    user_id = _get_current_user_id(request)
    updates = {k: v for k, v in body.dict(exclude_none=True).items()}
    updated = update_user_profile(user_id, updates)
    if not updated:
        raise HTTPException(status_code=404, detail="User not found")
    return UserProfileResponse(
        user_id=updated["user_id"],
        full_name=updated["full_name"],
        email=updated["email"],
        company=updated["company"],
        plan=updated["plan"],
        created_at=updated["created_at"],
        email_verified=updated["email_verified"],
    )


@router.put("/settings")
async def update_settings(request: Request, body: UpdateSettingsRequest):
    """Update the authenticated user's settings."""
    user_id = _get_current_user_id(request)
    settings = {k: v for k, v in body.dict(exclude_none=True).items()}
    result = update_user_settings(user_id, settings)
    if not result:
        raise HTTPException(status_code=404, detail="User not found")
    return {"settings": result}


@router.post("/change-password")
async def change_user_password(request: Request, body: ChangePasswordRequest):
    """Change the authenticated user's password."""
    user_id = _get_current_user_id(request)
    try:
        success = change_password(user_id, body.current_password, body.new_password)
        if not success:
            raise HTTPException(status_code=400, detail="Current password is incorrect")
        return {"detail": "Password changed successfully"}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


# ============================================================
# API KEYS MANAGEMENT
# ============================================================


@router.get("/api-keys")
async def list_api_keys(request: Request):
    """List all API keys for the authenticated user."""
    user_id = _get_current_user_id(request)
    from api.services.auth_service import get_user_by_id
    user = get_user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    keys = user.get("api_keys", [])
    return keys


@router.post("/api-keys")
async def create_api_key(request: Request, body: CreateApiKeyRequest):
    """Create a new API key for the authenticated user."""
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="API key name is required")

    user_id = _get_current_user_id(request)
    from api.services.auth_service import get_user_by_id
    from api.services.user_service import _save_users
    import secrets
    import time

    user = get_user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    api_key = "ak_" + secrets.token_hex(16)
    api_secret = secrets.token_hex(32)
    new_key = {
        "id": f"key_{int(time.time() * 1000)}",
        "name": name,
        "api_key": api_key,
        "api_secret": api_secret,
        "key_preview": api_key[:8] + "..." + api_key[-4:],
        "permissions": ["read"],
        "is_active": True,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "last_used": None,
        "requests_today": 0,
    }
    keys = user.get("api_keys", [])
    keys.append(new_key)
    user["api_keys"] = keys
    _save_users()
    return new_key


@router.delete("/api-keys/{key_id}")
async def delete_api_key(request: Request, key_id: str):
    """Delete an API key."""
    user_id = _get_current_user_id(request)
    from api.services.auth_service import get_user_by_id
    from api.services.user_service import _save_users
    user = get_user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    keys = user.get("api_keys", [])
    user["api_keys"] = [k for k in keys if k.get("id") != key_id]
    _save_users()
    return {"detail": "API key deleted"}


# ============================================================
# EXCHANGE CONNECTIONS
# ============================================================


@router.get("/exchanges", response_model=list[ExchangeConnectionResponse])
async def list_exchange_connections(request: Request):
    """List all exchange connections for the authenticated user."""
    user_id = _get_current_user_id(request)
    connections = get_exchange_connections(user_id)
    return [
        ExchangeConnectionResponse(
            id=c["id"],
            exchange=c["exchange"],
            label=c["label"],
            connected_at=c["connected_at"],
            is_active=c.get("is_active", True),
            balance=c.get("balance", 0.0),
        )
        for c in connections
    ]


@router.post("/exchanges", response_model=ExchangeConnectionResponse)
async def add_exchange(request: Request, body: ExchangeConnectionRequest):
    """Add a new exchange connection."""
    user_id = _get_current_user_id(request)
    connection = add_exchange_connection(
        user_id=user_id,
        exchange=body.exchange,
        api_key=body.api_key,
        api_secret=body.api_secret,
        label=body.label,
    )
    if not connection:
        raise HTTPException(status_code=404, detail="User not found")
    return ExchangeConnectionResponse(
        id=connection["id"],
        exchange=connection["exchange"],
        label=connection["label"],
        connected_at=connection["connected_at"],
        is_active=connection.get("is_active", True),
        balance=connection.get("balance", 0.0),
    )


@router.delete("/exchanges/{connection_id}")
async def remove_exchange(request: Request, connection_id: str):
    """Remove an exchange connection."""
    user_id = _get_current_user_id(request)
    success = remove_exchange_connection(user_id, connection_id)
    if not success:
        raise HTTPException(status_code=404, detail="Connection not found")
    return {"detail": "Exchange connection removed"}


# ============================================================
# WALLET
# ============================================================


@router.get("/wallet", response_model=BalanceResponse)
async def get_wallet(request: Request):
    """Get the authenticated user's wallet balance and exchange balances."""
    user_id = _get_current_user_id(request)
    user = get_user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    connections = get_exchange_connections(user_id)
    exchange_balances = []
    total_exchange_balance = 0.0
    for c in connections:
        bal = c.get("balance", 0.0)
        exchange_balances.append({
            "exchange": c["exchange"],
            "label": c["label"],
            "balance": bal,
            "is_active": c.get("is_active", True),
        })
        total_exchange_balance += bal

    return BalanceResponse(
        balance=user.get("balance", 0.0),
        total_deposits=user.get("total_deposits", 0.0),
        total_withdrawals=user.get("total_withdrawals", 0.0),
        exchange_balances=exchange_balances,
        total_exchange_balance=total_exchange_balance,
    )


@router.post("/wallet/deposit", response_model=BalanceResponse)
async def deposit(request: Request, body: DepositRequest):
    """Deposit funds into the user's wallet."""
    user_id = _get_current_user_id(request)
    try:
        new_balance = update_balance(user_id, body.amount, "deposit")
        if new_balance is None:
            raise HTTPException(status_code=404, detail="User not found")
        return await get_wallet(request)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/wallet/withdraw", response_model=BalanceResponse)
async def withdraw(request: Request, body: WithdrawRequest):
    """Withdraw funds from the user's wallet."""
    user_id = _get_current_user_id(request)
    try:
        new_balance = update_balance(user_id, body.amount, "withdrawal")
        if new_balance is None:
            raise HTTPException(status_code=404, detail="User not found")
        return await get_wallet(request)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


# ============================================================
# 2FA / MFA ENDPOINTS
# ============================================================


@router.post("/2fa/setup", response_model=Setup2FAResponse)
async def setup_2fa(request: Request, body: Setup2FARequest = None):
    """
    Initiate 2FA setup for the authenticated user.

    Generates a TOTP secret, provisioning URI, and backup codes.
    The user must scan the QR code and verify with a code before enabling.
    """
    user_id = _get_current_user_id(request)
    user = get_user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # Check if 2FA is already enabled
    if is_2fa_enabled(user_id):
        raise HTTPException(status_code=400, detail="2FA is already enabled. Disable it first to reconfigure.")

    totp = get_totp_manager()

    # Generate secret and provisioning URI
    secret = totp.generate_secret()
    qr_code_uri = totp.generate_provisioning_uri(secret, user["email"])

    # Generate backup codes
    backup_codes = totp.generate_backup_codes(8)

    # Store the secret and backup codes (not yet enabled)
    set_2fa_secret(user_id, secret, backup_codes)

    logger.info(f"2FA setup initiated for user: user_id={user_id[:8]}...")

    return Setup2FAResponse(
        secret=secret,
        qr_code_uri=qr_code_uri,
        backup_codes=backup_codes,
    )


@router.post("/2fa/verify")
async def verify_2fa(request: Request, body: Verify2FARequest):
    """
    Verify a TOTP code during 2FA setup.

    This validates that the user has correctly configured their authenticator app.
    Does NOT enable 2FA — call /auth/2fa/enable after successful verification.
    """
    user_id = _get_current_user_id(request)
    secret = get_2fa_secret(user_id)
    if not secret:
        raise HTTPException(status_code=400, detail="2FA setup not initiated. Call /auth/2fa/setup first.")

    totp = get_totp_manager()
    if totp.verify_code(secret, body.code):
        return {"verified": True, "detail": "TOTP code verified. Call /auth/2fa/enable to activate 2FA."}
    else:
        raise HTTPException(status_code=400, detail="Invalid TOTP code. Please try again.")


@router.post("/2fa/enable")
async def enable_2fa_endpoint(request: Request, body: Enable2FARequest):
    """
    Enable 2FA after successful setup and verification.

    Verifies the TOTP code one more time, then enables 2FA for the user.
    """
    user_id = _get_current_user_id(request)
    secret = get_2fa_secret(user_id)
    if not secret:
        raise HTTPException(status_code=400, detail="2FA setup not initiated. Call /auth/2fa/setup first.")

    if is_2fa_enabled(user_id):
        raise HTTPException(status_code=400, detail="2FA is already enabled.")

    totp = get_totp_manager()
    if not totp.verify_code(secret, body.code):
        raise HTTPException(status_code=400, detail="Invalid TOTP code. Please try again.")

    # Enable 2FA
    success = enable_2fa(user_id)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to enable 2FA")

    logger.info(f"2FA enabled for user: user_id={user_id[:8]}...")
    return {"detail": "2FA has been enabled successfully."}


@router.post("/2fa/disable")
async def disable_2fa_endpoint(request: Request, body: Disable2FARequest):
    """
    Disable 2FA for the authenticated user.

    Requires current password and a valid TOTP code or backup code for security.
    """
    user_id = _get_current_user_id(request)
    user = get_user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # Verify password
    if user.get("password") != body.password:
        raise HTTPException(status_code=400, detail="Invalid password")

    # Verify TOTP code or backup code
    secret = get_2fa_secret(user_id)
    totp = get_totp_manager()

    code_valid = False
    if secret and totp.verify_code(secret, body.code):
        code_valid = True
    else:
        # Try backup code
        backup_codes = get_2fa_backup_codes(user_id)
        code_upper = body.code.strip().upper()
        if code_upper in backup_codes:
            code_valid = True
            # Remove used backup code
            updated = [c for c in backup_codes if c != code_upper]
            set_2fa_backup_codes(user_id, updated)

    if not code_valid:
        raise HTTPException(status_code=400, detail="Invalid 2FA code or backup code")

    # Disable 2FA
    success = disable_2fa(user_id)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to disable 2FA")

    logger.info(f"2FA disabled for user: user_id={user_id[:8]}...")
    return {"detail": "2FA has been disabled successfully."}


@router.get("/2fa/status", response_model=TwoFAStatusResponse)
async def get_2fa_status_endpoint(request: Request):
    """
    Get the 2FA status for the authenticated user.
    """
    user_id = _get_current_user_id(request)
    status = get_2fa_status(user_id)
    return TwoFAStatusResponse(**status)


@router.post("/2fa/login", response_model=TwoFALoginResponse)
async def login_with_2fa(request: TwoFALoginRequest):
    """
    Complete login with 2FA code.

    After initial authentication returns a temp_token (when 2FA is enabled),
    this endpoint verifies the TOTP/backup code and issues JWT tokens.
    """
    try:
        access_token, refresh_token, expires_in = verify_2fa_and_issue_tokens(
            request.temp_token, request.code
        )
        return TwoFALoginResponse(
            access_token=access_token,
            refresh_token=refresh_token,
            token_type="bearer",
            expires_in=expires_in,
        )
    except UnauthorizedException as e:
        raise HTTPException(status_code=401, detail=str(e))


# ============================================================
# RBAC / ROLE MANAGEMENT ENDPOINTS
# ============================================================


@router.get("/roles", response_model=list[RoleInfo])
async def list_roles(request: Request):
    """List all available roles with their permissions."""
    from api.services.rbac_service import get_rbac_service
    rbac = get_rbac_service()
    return rbac.list_available_roles()


@router.get("/permissions", response_model=list[PermissionCategory])
async def list_permissions(request: Request):
    """List all available permissions grouped by category."""
    from api.services.rbac_service import get_rbac_service
    rbac = get_rbac_service()
    return rbac.list_all_permissions()


@router.get("/role", response_model=UserRoleResponse)
async def get_my_role(request: Request):
    """Get the authenticated user's role and effective permissions."""
    from api.services.rbac_service import Role, get_rbac_service

    api_key = getattr(request.state, "api_key", "")
    user = get_user_by_api_key(api_key)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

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

    return UserRoleResponse(
        user_id=user["user_id"],
        role=user_role,
        permissions=sorted(p.value for p in user_perms.permissions),
        custom_permissions=custom_perms,
        denied_permissions=denied_perms,
    )


# ============================================================
# ADMIN ENDPOINTS
# ============================================================


@router.get("/admin/users", response_model=list[AdminUserListItem])
async def admin_list_users(request: Request):
    """Admin: list all registered users."""
    from api.services.rbac_service import Role, get_rbac_service

    # Verify admin role
    api_key = getattr(request.state, "api_key", "")
    user = get_user_by_api_key(api_key)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required")

    user_role = user.get("role", "viewer")
    try:
        role_enum = Role(user_role)
    except ValueError:
        role_enum = Role.VIEWER

    rbac = get_rbac_service()
    if not rbac.is_role_at_least(role_enum, Role.ADMIN):
        raise ForbiddenException("Admin access required")

    return get_all_users()


@router.put("/admin/users/{user_id}")
async def admin_update_user_endpoint(
    request: Request, user_id: str, body: AdminUserUpdateRequest
):
    """Admin: update a user's plan, active status, role, or email verification."""
    from api.services.rbac_service import Role, get_rbac_service

    # Verify admin role
    api_key = getattr(request.state, "api_key", "")
    actor = get_user_by_api_key(api_key)
    if not actor:
        raise HTTPException(status_code=401, detail="Authentication required")

    actor_role = actor.get("role", "viewer")
    try:
        actor_role_enum = Role(actor_role)
    except ValueError:
        actor_role_enum = Role.VIEWER

    rbac = get_rbac_service()
    if not rbac.is_role_at_least(actor_role_enum, Role.ADMIN):
        raise ForbiddenException("Admin access required")

    updates = {k: v for k, v in body.dict(exclude_none=True).items()}
    result = admin_update_user(user_id, updates)
    if not result:
        raise HTTPException(status_code=404, detail="User not found")
    return {"detail": "User updated", "user": result}


@router.put("/admin/users/{user_id}/role")
async def admin_update_user_role(
    request: Request, user_id: str, body: UpdateRoleRequest
):
    """
    Admin: update a user's RBAC role and custom permissions.

    Only admins can change roles. The new role cannot exceed the
    admin's own role level.
    """
    from api.services.rbac_service import Role, get_rbac_service

    # Verify admin role
    api_key = getattr(request.state, "api_key", "")
    actor = get_user_by_api_key(api_key)
    if not actor:
        raise HTTPException(status_code=401, detail="Authentication required")

    actor_role = actor.get("role", "viewer")
    try:
        actor_role_enum = Role(actor_role)
        new_role_enum = Role(body.role)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid role specified")

    rbac = get_rbac_service()

    # Check admin permission
    if not rbac.is_role_at_least(actor_role_enum, Role.ADMIN):
        raise ForbiddenException("Admin access required")

    # Validate role change
    target_user = get_user_by_id(user_id)
    if not target_user:
        raise HTTPException(status_code=404, detail="User not found")

    current_role_str = target_user.get("role", "viewer")
    try:
        current_role_enum = Role(current_role_str)
    except ValueError:
        current_role_enum = Role.VIEWER

    if not rbac.validate_role_change(current_role_enum, new_role_enum, actor_role_enum):
        raise ForbiddenException(
            f"Cannot change role from '{current_role_str}' to '{body.role}'. "
            f"Role cannot exceed the admin's own level."
        )

    # Update role
    set_user_role(user_id, body.role)

    # Update custom permissions if provided
    if body.custom_permissions is not None:
        set_user_custom_permissions(user_id, body.custom_permissions)

    # Update denied permissions if provided
    if body.denied_permissions is not None:
        set_user_denied_permissions(user_id, body.denied_permissions)

    logger.info(
        f"Role updated: user_id={user_id[:8]}..., "
        f"from={current_role_str}, to={body.role}, "
        f"by={actor['user_id'][:8]}..."
    )

    return {
        "detail": f"User role updated to '{body.role}'",
        "user_id": user_id,
        "role": body.role,
    }
