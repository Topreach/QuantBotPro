"""
Auth Models
===========
Pydantic models for authentication endpoints, including 2FA/MFA support
and Role-Based Access Control (RBAC).
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    """Request body for login."""
    api_key: str = Field(..., description="API key for authentication")
    api_secret: str = Field(..., description="API secret for authentication")


class EmailLoginRequest(BaseModel):
    """Request body for email/password login."""
    email: str = Field(..., description="User email address")
    password: str = Field(..., description="User password")


class RegisterRequest(BaseModel):
    """Request body for user registration."""
    email: str = Field(..., description="User email address")
    password: str = Field(..., description="Password (min 8 chars, upper+lower+digit)")
    full_name: str = Field(..., description="User's full name")
    company: Optional[str] = Field(None, description="Company name (optional)")


class RegisterResponse(BaseModel):
    """Response after successful registration."""
    user_id: str = Field(..., description="Unique user ID")
    api_key: str = Field(..., description="Generated API key")
    api_secret: str = Field(..., description="Generated API secret")
    message: str = Field(..., description="Success message")


class TokenResponse(BaseModel):
    """Response containing JWT tokens."""
    access_token: str = Field(..., description="JWT access token (short-lived)")
    refresh_token: str = Field(..., description="JWT refresh token (long-lived)")
    token_type: str = Field("bearer", description="Token type")
    expires_in: int = Field(..., description="Access token expiry in seconds")


class RefreshRequest(BaseModel):
    """Request body for token refresh."""
    refresh_token: str = Field(..., description="Valid refresh token")


class LogoutRequest(BaseModel):
    """Request body for logout."""
    refresh_token: str = Field(..., description="Refresh token to invalidate")


class UserInfo(BaseModel):
    """Authenticated user information."""
    username: str = Field(..., description="User/strategy identifier")
    api_key: str = Field(..., description="API key identifier")
    permissions: list[str] = Field(default_factory=lambda: ["read"], description="Granted permissions")


class UserProfileResponse(BaseModel):
    """User profile data."""
    user_id: str = Field(..., description="Unique user ID")
    full_name: str = Field(..., description="User's full name")
    email: str = Field(..., description="User email")
    company: str = Field("", description="Company name")
    plan: str = Field("free", description="Subscription plan")
    created_at: str = Field(..., description="Account creation date")
    email_verified: bool = Field(False, description="Whether email is verified")


class UpdateProfileRequest(BaseModel):
    """Request body for profile update."""
    full_name: Optional[str] = Field(None, description="New full name")
    company: Optional[str] = Field(None, description="New company name")


class UpdateSettingsRequest(BaseModel):
    """Request body for settings update."""
    notifications: Optional[bool] = Field(None, description="Enable notifications")
    theme: Optional[str] = Field(None, description="UI theme (dark/light)")
    timezone: Optional[str] = Field(None, description="Timezone")


class ChangePasswordRequest(BaseModel):
    """Request body for password change."""
    current_password: str = Field(..., description="Current password")
    new_password: str = Field(..., description="New password")


class CreateApiKeyRequest(BaseModel):
    """Request body for creating an API key."""
    name: str = Field(..., description="Name for the API key")


class ExchangeConnectionRequest(BaseModel):
    """Request body for adding an exchange connection."""
    exchange: str = Field(..., description="Exchange name (binance, okx, etc.)")
    api_key: str = Field(..., description="Exchange API key")
    api_secret: str = Field(..., description="Exchange API secret")
    label: Optional[str] = Field(None, description="Friendly label for this connection")


class ExchangeConnectionResponse(BaseModel):
    """An exchange connection."""
    id: str = Field(..., description="Connection ID")
    exchange: str = Field(..., description="Exchange name")
    label: str = Field(..., description="Connection label")
    connected_at: str = Field(..., description="When connected")
    is_active: bool = Field(True, description="Whether connection is active")
    balance: float = Field(0.0, description="Exchange balance")


class ExchangeBalanceItem(BaseModel):
    """Balance from a connected exchange."""
    exchange: str = Field(..., description="Exchange name")
    label: str = Field(..., description="Connection label")
    balance: float = Field(..., description="Exchange balance in USD equivalent")
    is_active: bool = Field(True, description="Whether connection is active")


class BalanceResponse(BaseModel):
    """User balance information."""
    balance: float = Field(..., description="Current wallet balance (manual deposits)")
    total_deposits: float = Field(..., description="Total deposits")
    total_withdrawals: float = Field(..., description="Total withdrawals")
    exchange_balances: List[ExchangeBalanceItem] = Field(
        default_factory=list,
        description="Balances from connected exchanges",
    )
    total_exchange_balance: float = Field(
        0.0,
        description="Sum of all connected exchange balances in USD equivalent",
    )


class DepositRequest(BaseModel):
    """Request body for deposit."""
    amount: float = Field(..., gt=0, description="Amount to deposit")


class WithdrawRequest(BaseModel):
    """Request body for withdrawal."""
    amount: float = Field(..., gt=0, description="Amount to withdraw")


class AdminUserUpdateRequest(BaseModel):
    """Admin: update user fields."""
    plan: Optional[str] = Field(None, description="Subscription plan")
    is_active: Optional[bool] = Field(None, description="Whether user is active")
    email_verified: Optional[bool] = Field(None, description="Email verified status")


class AdminUserListItem(BaseModel):
    """Admin: user list item."""
    user_id: str
    email: str
    full_name: str
    plan: str
    created_at: str
    is_active: bool
    balance: float
    exchange_count: int
    role: str = Field("viewer", description="User's RBAC role")


# ============================================================
# 2FA / MFA Models
# ============================================================


class Setup2FARequest(BaseModel):
    """Request to initiate 2FA setup (no body needed, just auth)."""
    pass


class Setup2FAResponse(BaseModel):
    """Response containing 2FA setup information."""
    secret: str = Field(..., description="TOTP secret key (base32)")
    qr_code_uri: str = Field(..., description="otpauth:// URI for QR code generation")
    backup_codes: List[str] = Field(..., description="One-time backup codes (save these!)")


class Verify2FARequest(BaseModel):
    """Request to verify a TOTP code during setup."""
    code: str = Field(..., description="6-digit TOTP code from authenticator app")


class Enable2FARequest(BaseModel):
    """Request to enable 2FA after successful verification."""
    code: str = Field(..., description="6-digit TOTP code to verify before enabling")


class Disable2FARequest(BaseModel):
    """Request to disable 2FA."""
    code: str = Field(..., description="Current TOTP code or backup code")
    password: str = Field(..., description="Current password for security confirmation")


class TwoFAStatusResponse(BaseModel):
    """Current 2FA status for the user."""
    enabled: bool = Field(..., description="Whether 2FA is enabled")
    setup_completed: bool = Field(..., description="Whether 2FA setup has been completed")
    enabled_at: Optional[str] = Field(None, description="When 2FA was enabled")


class TwoFALoginRequest(BaseModel):
    """Request to complete login with 2FA code."""
    temp_token: str = Field(..., description="Temporary token from initial login")
    code: str = Field(..., description="6-digit TOTP code or backup code")


class TwoFALoginResponse(BaseModel):
    """Response after successful 2FA verification during login."""
    access_token: str = Field(..., description="JWT access token")
    refresh_token: str = Field(..., description="JWT refresh token")
    token_type: str = Field("bearer", description="Token type")
    expires_in: int = Field(..., description="Access token expiry in seconds")


# ============================================================
# RBAC Models
# ============================================================


class RoleInfo(BaseModel):
    """Information about a role."""
    role: str = Field(..., description="Role identifier")
    permissions: List[str] = Field(..., description="Permissions granted to this role")
    permission_count: int = Field(..., description="Number of permissions")


class PermissionCategory(BaseModel):
    """Permissions grouped by category."""
    category: str = Field(..., description="Permission category")
    permissions: List[Dict[str, str]] = Field(..., description="List of permissions in this category")


class UserRoleResponse(BaseModel):
    """User's current role and permissions."""
    user_id: str = Field(..., description="User ID")
    role: str = Field(..., description="Current role")
    permissions: List[str] = Field(..., description="Effective permissions")
    custom_permissions: List[str] = Field(default_factory=list, description="Custom granted permissions")
    denied_permissions: List[str] = Field(default_factory=list, description="Explicitly denied permissions")


class UpdateRoleRequest(BaseModel):
    """Request to update a user's role."""
    role: str = Field(..., description="New role to assign")
    custom_permissions: Optional[List[str]] = Field(None, description="Additional permissions to grant")
    denied_permissions: Optional[List[str]] = Field(None, description="Permissions to explicitly deny")


# ============================================================
# Password Reset Models
# ============================================================


class ForgotPasswordRequest(BaseModel):
    """Request body for forgot password."""
    email: str = Field(..., description="Registered email address")


class ResetPasswordRequest(BaseModel):
    """Request body for password reset."""
    token: str = Field(..., description="Password reset token (from email link)")
    new_password: str = Field(..., description="New password (min 8 chars, upper+lower+digit)")
