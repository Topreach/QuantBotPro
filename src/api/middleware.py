"""
API Middleware
=============
Authentication, rate limiting, CORS, error handling, and RBAC permission
checking middleware.
"""

import time
from typing import Any, Callable, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from jose import JWTError, jwt

from api.config import api_config


# =============================================================================
# JWT Authentication
# =============================================================================

class JWTAuthMiddleware:
    """JWT token validation and user extraction."""

    def __init__(self, secret: str, algorithm: str = "HS256"):
        self.secret = secret
        self.algorithm = algorithm

    def create_access_token(self, data: Dict[str, Any]) -> str:
        """Create a short-lived access token."""
        from datetime import datetime, timedelta, timezone

        to_encode = data.copy()
        expire = datetime.now(timezone.utc) + timedelta(
            minutes=api_config.jwt_access_expire_minutes
        )
        to_encode.update({"exp": expire, "type": "access"})
        return jwt.encode(to_encode, self.secret, algorithm=self.algorithm)

    def create_refresh_token(self, data: Dict[str, Any]) -> str:
        """Create a long-lived refresh token."""
        from datetime import datetime, timedelta, timezone

        to_encode = data.copy()
        expire = datetime.now(timezone.utc) + timedelta(
            days=api_config.jwt_refresh_expire_days
        )
        to_encode.update({"exp": expire, "type": "refresh"})
        return jwt.encode(to_encode, self.secret, algorithm=self.algorithm)

    def decode_token(self, token: str) -> Optional[Dict[str, Any]]:
        """Decode and validate a JWT token."""
        try:
            payload = jwt.decode(token, self.secret, algorithms=[self.algorithm])
            return payload
        except JWTError:
            return None

    def verify_token(self, token: str) -> Optional[Dict[str, Any]]:
        """
        Verify a JWT token (alias for decode_token).
        
        Used by WebSocket endpoint for token validation.
        Returns payload dict if valid, None otherwise.
        """
        return self.decode_token(token)


# Global instance for use in dependencies
_jwt_auth_instance: Optional[JWTAuthMiddleware] = None


def set_jwt_auth_instance(auth: JWTAuthMiddleware):
    """Set the global JWT auth instance for use in dependencies."""
    global _jwt_auth_instance
    _jwt_auth_instance = auth


def get_jwt_auth_instance() -> JWTAuthMiddleware:
    """Get the global JWT auth instance."""
    global _jwt_auth_instance
    if _jwt_auth_instance is None:
        raise RuntimeError("JWT auth middleware not initialized")
    return _jwt_auth_instance


# =============================================================================
# Rate Limiting
# =============================================================================

class RateLimiter:
    """Simple in-memory rate limiter."""

    def __init__(self, max_requests: int = 100, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.requests: Dict[str, List[float]] = {}

    def check(self, key: str) -> bool:
        """Check if request is allowed. Returns True if allowed."""
        now = time.time()
        window_start = now - self.window_seconds

        if key not in self.requests:
            self.requests[key] = []

        # Clean old entries
        self.requests[key] = [t for t in self.requests[key] if t > window_start]

        if len(self.requests[key]) >= self.max_requests:
            return False

        self.requests[key].append(now)
        return True


# Global rate limiter instance (lazy initialization)
_rate_limiter_instance: Optional[RateLimiter] = None


def get_rate_limiter() -> RateLimiter:
    """Get or create the global rate limiter instance."""
    global _rate_limiter_instance
    if _rate_limiter_instance is None:
        _rate_limiter_instance = RateLimiter(
            max_requests=api_config.rate_limit_per_minute
        )
    return _rate_limiter_instance


# =============================================================================
# Middleware Setup
# =============================================================================

def setup_middleware(app: FastAPI) -> JWTAuthMiddleware:
    """Configure all middleware for the FastAPI app."""
    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=api_config.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # JWT Auth middleware
    jwt_auth = JWTAuthMiddleware(
        secret=api_config.jwt_secret,
        algorithm=api_config.jwt_algorithm,
    )

    # Store the instance globally for use in dependencies
    set_jwt_auth_instance(jwt_auth)

    return jwt_auth


# =============================================================================
# Error Handlers
# =============================================================================

class AppException(HTTPException):
    """Base application exception."""

    def __init__(
        self,
        status_code: int,
        detail: str,
        error_code: Optional[str] = None,
    ):
        super().__init__(status_code=status_code, detail=detail)
        self.error_code = error_code


class UnauthorizedException(AppException):
    def __init__(self, detail: str = "Not authorized"):
        super().__init__(status_code=401, detail=detail, error_code="UNAUTHORIZED")


class ForbiddenException(AppException):
    """Raised when the user lacks the required permission."""
    def __init__(self, detail: str = "Insufficient permissions"):
        super().__init__(status_code=403, detail=detail, error_code="FORBIDDEN")


class NotFoundException(AppException):
    def __init__(self, detail: str = "Resource not found"):
        super().__init__(status_code=404, detail=detail, error_code="NOT_FOUND")


class RateLimitException(AppException):
    def __init__(self, detail: str = "Rate limit exceeded"):
        super().__init__(status_code=429, detail=detail, error_code="RATE_LIMITED")


class KillSwitchActiveException(AppException):
    def __init__(self, detail: str = "Kill switch is active"):
        super().__init__(status_code=503, detail=detail, error_code="KILL_SWITCH_ACTIVE")


def setup_error_handlers(app: FastAPI):
    """Register custom error handlers."""
    @app.exception_handler(AppException)
    async def app_exception_handler(request: Request, exc: AppException):
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "detail": exc.detail,
                "error_code": exc.error_code,
            },
        )

    @app.exception_handler(Exception)
    async def general_exception_handler(request: Request, exc: Exception):
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error", "error_code": "INTERNAL_ERROR"},
        )


# =============================================================================
# RBAC Permission Dependency
# =============================================================================


class PermissionDependency:
    """
    FastAPI dependency for checking RBAC permissions on endpoints.

    Usage:
        @router.get("/trading/orders")
        async def get_orders(
            request: Request,
            _=Depends(PermissionDependency(Permission.TRADE_VIEW)),
        ):
            ...

    This extracts the user's role from the JWT token, builds their
    effective permissions via RBACService, and checks the required permission.
    """

    def __init__(self, permission: "Permission"):
        from api.services.rbac_service import Permission as RBACPermission, get_rbac_service

        self.permission = permission
        self._rbac_permission = RBACPermission

    async def __call__(self, request: Request):
        from api.services.rbac_service import get_rbac_service

        # Extract user info from request state (set by JWT auth middleware)
        api_key = getattr(request.state, "api_key", None)
        user_role = getattr(request.state, "user_role", None)

        if not api_key:
            raise UnauthorizedException("Authentication required")

        # Get user's role from request state or fall back to API key lookup
        if not user_role:
            from api.services.user_service import get_user_by_api_key
            user = get_user_by_api_key(api_key)
            if not user:
                raise UnauthorizedException("User not found")
            user_role = user.get("role", "viewer")
            request.state.user_role = user_role

        # Build effective permissions
        rbac = get_rbac_service()
        from api.services.rbac_service import Role
        try:
            role_enum = Role(user_role)
        except ValueError:
            role_enum = Role.VIEWER

        user_perms = rbac.build_user_permissions(
            user_id=api_key,
            role=role_enum,
        )

        # Check permission
        if not user_perms.has_permission(self.permission):
            raise ForbiddenException(
                f"Missing required permission: {self.permission.value}"
            )

        # Store permissions on request state for downstream use
        request.state.user_permissions = user_perms
        return True


def require_role(minimum_role: str):
    """
    FastAPI dependency factory for requiring a minimum role level.

    Usage:
        @router.get("/admin/users")
        async def list_users(
            request: Request,
            _=Depends(require_role("admin")),
        ):
            ...

    Args:
        minimum_role: The minimum role required (viewer, trader, developer, admin)
    """
    from api.services.rbac_service import Role, get_rbac_service

    async def dependency(request: Request):
        api_key = getattr(request.state, "api_key", None)
        if not api_key:
            raise UnauthorizedException("Authentication required")

        user_role = getattr(request.state, "user_role", None)
        if not user_role:
            from api.services.user_service import get_user_by_api_key
            user = get_user_by_api_key(api_key)
            if not user:
                raise UnauthorizedException("User not found")
            user_role = user.get("role", "viewer")
            request.state.user_role = user_role

        try:
            user_role_enum = Role(user_role)
            min_role_enum = Role(minimum_role)
        except ValueError:
            raise ForbiddenException(f"Invalid role specification")

        rbac = get_rbac_service()
        if not rbac.is_role_at_least(user_role_enum, min_role_enum):
            raise ForbiddenException(
                f"Role '{user_role}' is insufficient. Minimum required: '{minimum_role}'"
            )
        return True

    return dependency


def get_current_user(request: Request) -> Dict[str, Any]:
    """
    FastAPI dependency that extracts the authenticated user from the request.

    Raises HTTPException 401 if not authenticated.
    Returns the user dict if authenticated.
    """
    from api.services.user_service import get_user_by_api_key

    api_key = getattr(request.state, "api_key", None)
    if not api_key:
        raise UnauthorizedException("Authentication required")

    user = get_user_by_api_key(api_key)
    if not user:
        raise UnauthorizedException("User not found")

    return user
