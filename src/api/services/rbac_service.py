"""
RBAC Service
============
Granular Role-Based Access Control system with hierarchical roles,
permission sets, and policy evaluation for the trading platform.

Role Hierarchy:
  admin > developer > trader > viewer

Built-in Roles:
  - admin:      Full system access, user management, billing, risk controls
  - developer:  Strategy development, backtesting, model management
  - trader:     Trading operations, portfolio management, basic analytics
  - viewer:     Read-only access to dashboards and reports

Permission Categories:
  - trading:    Place/cancel orders, manage positions
  - portfolio:  View/manage portfolio allocation
  - risk:       View/manage risk parameters
  - strategies: Develop/deploy/manage trading strategies
  - backtest:   Run backtests and walk-forward analysis
  - models:     Manage AI/ML models
  - data:       Access market data and feeds
  - admin:      User management, system configuration
  - billing:    View/manage billing and subscriptions
  - api:        Manage API keys
  - team:       Manage team collaboration
  - audit:      View audit logs
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


# =============================================================================
# Permission Definitions
# =============================================================================


class Permission(str, Enum):
    """Granular permission identifiers."""

    # Trading
    TRADE_EXECUTE = "trading:execute"
    TRADE_VIEW = "trading:view"
    TRADE_CANCEL = "trading:cancel"
    TRADE_MODIFY = "trading:modify"

    # Portfolio
    PORTFOLIO_VIEW = "portfolio:view"
    PORTFOLIO_MANAGE = "portfolio:manage"
    PORTFOLIO_REBALANCE = "portfolio:rebalance"

    # Risk
    RISK_VIEW = "risk:view"
    RISK_MANAGE = "risk:manage"
    RISK_KILL_SWITCH = "risk:kill_switch"

    # Strategies
    STRATEGY_VIEW = "strategies:view"
    STRATEGY_CREATE = "strategies:create"
    STRATEGY_DEPLOY = "strategies:deploy"
    STRATEGY_MODIFY = "strategies:modify"
    STRATEGY_DELETE = "strategies:delete"

    # Backtesting
    BACKTEST_RUN = "backtest:run"
    BACKTEST_VIEW = "backtest:view"
    BACKTEST_EXPORT = "backtest:export"

    # Models
    MODEL_VIEW = "models:view"
    MODEL_TRAIN = "models:train"
    MODEL_DEPLOY = "models:deploy"
    MODEL_MODIFY = "models:modify"

    # Data
    DATA_VIEW = "data:view"
    DATA_IMPORT = "data:import"
    DATA_EXPORT = "data:export"
    DATA_MANAGE = "data:manage"

    # Admin
    ADMIN_USERS = "admin:users"
    ADMIN_SYSTEM = "admin:system"
    ADMIN_CONFIG = "admin:config"

    # Billing
    BILLING_VIEW = "billing:view"
    BILLING_MANAGE = "billing:manage"
    BILLING_REFUND = "billing:refund"

    # API
    API_KEYS_VIEW = "api:keys_view"
    API_KEYS_CREATE = "api:keys_create"
    API_KEYS_REVOKE = "api:keys_revoke"

    # Team
    TEAM_VIEW = "team:view"
    TEAM_MANAGE = "team:manage"
    TEAM_INVITE = "team:invite"

    # Audit
    AUDIT_VIEW = "audit:view"
    AUDIT_EXPORT = "audit:export"

    # Marketplace
    MARKETPLACE_VIEW = "marketplace:view"
    MARKETPLACE_PUBLISH = "marketplace:publish"
    MARKETPLACE_PURCHASE = "marketplace:purchase"


# =============================================================================
# Role Definitions
# =============================================================================


class Role(str, Enum):
    """System roles with hierarchical permissions."""
    ADMIN = "admin"
    DEVELOPER = "developer"
    TRADER = "trader"
    VIEWER = "viewer"


# Built-in role-to-permission mappings
ROLE_PERMISSIONS: Dict[Role, Set[Permission]] = {
    Role.ADMIN: {
        # Full access to everything
        Permission.TRADE_EXECUTE, Permission.TRADE_VIEW, Permission.TRADE_CANCEL, Permission.TRADE_MODIFY,
        Permission.PORTFOLIO_VIEW, Permission.PORTFOLIO_MANAGE, Permission.PORTFOLIO_REBALANCE,
        Permission.RISK_VIEW, Permission.RISK_MANAGE, Permission.RISK_KILL_SWITCH,
        Permission.STRATEGY_VIEW, Permission.STRATEGY_CREATE, Permission.STRATEGY_DEPLOY,
        Permission.STRATEGY_MODIFY, Permission.STRATEGY_DELETE,
        Permission.BACKTEST_RUN, Permission.BACKTEST_VIEW, Permission.BACKTEST_EXPORT,
        Permission.MODEL_VIEW, Permission.MODEL_TRAIN, Permission.MODEL_DEPLOY, Permission.MODEL_MODIFY,
        Permission.DATA_VIEW, Permission.DATA_IMPORT, Permission.DATA_EXPORT, Permission.DATA_MANAGE,
        Permission.ADMIN_USERS, Permission.ADMIN_SYSTEM, Permission.ADMIN_CONFIG,
        Permission.BILLING_VIEW, Permission.BILLING_MANAGE, Permission.BILLING_REFUND,
        Permission.API_KEYS_VIEW, Permission.API_KEYS_CREATE, Permission.API_KEYS_REVOKE,
        Permission.TEAM_VIEW, Permission.TEAM_MANAGE, Permission.TEAM_INVITE,
        Permission.AUDIT_VIEW, Permission.AUDIT_EXPORT,
        Permission.MARKETPLACE_VIEW, Permission.MARKETPLACE_PUBLISH, Permission.MARKETPLACE_PURCHASE,
    },
    Role.DEVELOPER: {
        # Strategy development, backtesting, model management
        Permission.TRADE_VIEW,
        Permission.PORTFOLIO_VIEW,
        Permission.RISK_VIEW,
        Permission.STRATEGY_VIEW, Permission.STRATEGY_CREATE, Permission.STRATEGY_DEPLOY,
        Permission.STRATEGY_MODIFY, Permission.STRATEGY_DELETE,
        Permission.BACKTEST_RUN, Permission.BACKTEST_VIEW, Permission.BACKTEST_EXPORT,
        Permission.MODEL_VIEW, Permission.MODEL_TRAIN, Permission.MODEL_DEPLOY, Permission.MODEL_MODIFY,
        Permission.DATA_VIEW, Permission.DATA_IMPORT, Permission.DATA_EXPORT,
        Permission.API_KEYS_VIEW, Permission.API_KEYS_CREATE,
        Permission.TEAM_VIEW,
        Permission.MARKETPLACE_VIEW, Permission.MARKETPLACE_PUBLISH,
    },
    Role.TRADER: {
        # Trading operations, portfolio management
        Permission.TRADE_EXECUTE, Permission.TRADE_VIEW, Permission.TRADE_CANCEL, Permission.TRADE_MODIFY,
        Permission.PORTFOLIO_VIEW, Permission.PORTFOLIO_MANAGE,
        Permission.RISK_VIEW,
        Permission.STRATEGY_VIEW,
        Permission.BACKTEST_VIEW,
        Permission.MODEL_VIEW,
        Permission.DATA_VIEW,
        Permission.BILLING_VIEW,
        Permission.API_KEYS_VIEW,
        Permission.TEAM_VIEW,
        Permission.MARKETPLACE_VIEW, Permission.MARKETPLACE_PURCHASE,
    },
    Role.VIEWER: {
        # Read-only access
        Permission.TRADE_VIEW,
        Permission.PORTFOLIO_VIEW,
        Permission.RISK_VIEW,
        Permission.STRATEGY_VIEW,
        Permission.BACKTEST_VIEW,
        Permission.MODEL_VIEW,
        Permission.DATA_VIEW,
        Permission.BILLING_VIEW,
        Permission.MARKETPLACE_VIEW,
    },
}

# Plan-based role assignments (default role per plan tier)
PLAN_DEFAULT_ROLES: Dict[str, Role] = {
    "free": Role.VIEWER,
    "pro": Role.TRADER,
    "enterprise": Role.ADMIN,
}

# Role hierarchy for inheritance (higher index = more privileged)
ROLE_HIERARCHY: List[Role] = [
    Role.VIEWER,
    Role.TRADER,
    Role.DEVELOPER,
    Role.ADMIN,
]


# =============================================================================
# RBAC Engine
# =============================================================================


@dataclass
class UserPermissions:
    """Represents a user's effective permissions."""
    user_id: str
    role: Role
    permissions: Set[Permission] = field(default_factory=set)
    custom_permissions: Set[Permission] = field(default_factory=set)
    denied_permissions: Set[Permission] = field(default_factory=set)
    resource_restrictions: Dict[str, List[str]] = field(default_factory=dict)

    def has_permission(self, permission: Permission) -> bool:
        """Check if the user has a specific permission."""
        if permission in self.denied_permissions:
            return False
        return permission in self.permissions

    def has_any_permission(self, *permissions: Permission) -> bool:
        """Check if the user has any of the given permissions."""
        return any(self.has_permission(p) for p in permissions)

    def has_all_permissions(self, *permissions: Permission) -> bool:
        """Check if the user has all of the given permissions."""
        return all(self.has_permission(p) for p in permissions)

    def can_access_resource(self, resource_type: str, resource_id: str) -> bool:
        """Check if the user can access a specific resource."""
        restrictions = self.resource_restrictions.get(resource_type, [])
        if not restrictions:
            return True  # No restrictions = access to all
        return resource_id in restrictions

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "user_id": self.user_id,
            "role": self.role.value,
            "permissions": sorted(p.value for p in self.permissions),
            "custom_permissions": sorted(p.value for p in self.custom_permissions),
            "denied_permissions": sorted(p.value for p in self.denied_permissions),
        }


class RBACService:
    """
    Core RBAC engine for permission evaluation and management.

    Provides methods to:
    - Resolve effective permissions for a user
    - Check permission grants
    - Manage roles and custom permissions
    - Validate role transitions
    """

    def __init__(self):
        self._role_permissions: Dict[Role, Set[Permission]] = {
            role: perms.copy() for role, perms in ROLE_PERMISSIONS.items()
        }

    def get_role_permissions(self, role: Role) -> Set[Permission]:
        """Get the base permissions for a role."""
        return self._role_permissions.get(role, set()).copy()

    def get_effective_permissions(
        self,
        role: Role,
        custom_permissions: Optional[List[str]] = None,
        denied_permissions: Optional[List[str]] = None,
    ) -> Set[Permission]:
        """
        Compute effective permissions combining role base + custom - denied.

        Args:
            role: The user's role
            custom_permissions: Additional permissions granted to the user
            denied_permissions: Permissions explicitly denied for the user

        Returns:
            Set of effective Permission enums
        """
        base = self.get_role_permissions(role)
        custom = set()
        if custom_permissions:
            for p in custom_permissions:
                try:
                    custom.add(Permission(p))
                except ValueError:
                    logger.warning(f"Unknown custom permission: {p}")

        denied = set()
        if denied_permissions:
            for p in denied_permissions:
                try:
                    denied.add(Permission(p))
                except ValueError:
                    logger.warning(f"Unknown denied permission: {p}")

        effective = (base | custom) - denied
        return effective

    def build_user_permissions(
        self,
        user_id: str,
        role: Role,
        custom_permissions: Optional[List[str]] = None,
        denied_permissions: Optional[List[str]] = None,
        resource_restrictions: Optional[Dict[str, List[str]]] = None,
    ) -> UserPermissions:
        """
        Build a UserPermissions object for a user.

        Args:
            user_id: The user's ID
            role: The user's role
            custom_permissions: Additional permissions
            denied_permissions: Explicitly denied permissions
            resource_restrictions: Resource-level access restrictions

        Returns:
            UserPermissions instance
        """
        effective = self.get_effective_permissions(role, custom_permissions, denied_permissions)

        custom_set = set()
        if custom_permissions:
            for p in custom_permissions:
                try:
                    custom_set.add(Permission(p))
                except ValueError:
                    pass

        denied_set = set()
        if denied_permissions:
            for p in denied_permissions:
                try:
                    denied_set.add(Permission(p))
                except ValueError:
                    pass

        return UserPermissions(
            user_id=user_id,
            role=role,
            permissions=effective,
            custom_permissions=custom_set,
            denied_permissions=denied_set,
            resource_restrictions=resource_restrictions or {},
        )

    def check_permission(
        self,
        user_permissions: UserPermissions,
        required_permission: Permission,
    ) -> bool:
        """
        Check if a user has a specific permission.

        Args:
            user_permissions: The user's permissions object
            required_permission: The permission to check

        Returns:
            True if the user has the permission
        """
        return user_permissions.has_permission(required_permission)

    def check_any_permission(
        self,
        user_permissions: UserPermissions,
        *required_permissions: Permission,
    ) -> bool:
        """Check if the user has any of the required permissions."""
        return user_permissions.has_any_permission(*required_permissions)

    def check_all_permissions(
        self,
        user_permissions: UserPermissions,
        *required_permissions: Permission,
    ) -> bool:
        """Check if the user has all of the required permissions."""
        return user_permissions.has_all_permissions(*required_permissions)

    def validate_role_change(self, current_role: Role, new_role: Role, actor_role: Role) -> bool:
        """
        Validate whether a role change is allowed.

        Only admins can change roles. A user cannot be promoted above the
        actor's own role (an admin can assign any role; a developer cannot
        assign admin).

        Args:
            current_role: The user's current role
            new_role: The requested new role
            actor_role: The role of the user making the change

        Returns:
            True if the role change is permitted
        """
        if actor_role != Role.ADMIN:
            return False

        # Cannot change to a role higher than the actor's role
        actor_idx = ROLE_HIERARCHY.index(actor_role)
        new_idx = ROLE_HIERARCHY.index(new_role)
        if new_idx > actor_idx:
            return False

        return True

    def get_role_hierarchy_level(self, role: Role) -> int:
        """Get the hierarchy level of a role (0 = lowest)."""
        try:
            return ROLE_HIERARCHY.index(role)
        except ValueError:
            return -1

    def is_role_at_least(self, user_role: Role, minimum_role: Role) -> bool:
        """Check if a user's role is at least the minimum role."""
        user_level = self.get_role_hierarchy_level(user_role)
        min_level = self.get_role_hierarchy_level(minimum_role)
        return user_level >= min_level

    def get_default_role_for_plan(self, plan: str) -> Role:
        """Get the default role for a subscription plan."""
        return PLAN_DEFAULT_ROLES.get(plan, Role.VIEWER)

    def list_available_roles(self) -> List[Dict[str, Any]]:
        """List all available roles with their permissions."""
        return [
            {
                "role": role.value,
                "permissions": sorted(p.value for p in perms),
                "permission_count": len(perms),
            }
            for role, perms in self._role_permissions.items()
        ]

    def list_all_permissions(self) -> List[Dict[str, str]]:
        """List all available permissions grouped by category."""
        categories: Dict[str, List[Dict[str, str]]] = {}
        for perm in Permission:
            category = perm.value.split(":")[0]
            if category not in categories:
                categories[category] = []
            categories[category].append({
                "permission": perm.value,
                "description": perm.value.replace(":", " ").replace("_", " ").title(),
            })

        return [
            {"category": cat, "permissions": perms}
            for cat, perms in sorted(categories.items())
        ]


# =============================================================================
# Global Singleton
# =============================================================================

_rbac_service: Optional[RBACService] = None


def get_rbac_service() -> RBACService:
    """Get or create the global RBAC service instance."""
    global _rbac_service
    if _rbac_service is None:
        _rbac_service = RBACService()
    return _rbac_service


def require_permission(permission: Permission):
    """
    Decorator factory for requiring a specific permission.

    Usage:
        @router.get("/trading/orders")
        @require_permission(Permission.TRADE_VIEW)
        async def get_orders(request: Request):
            ...

    This is a convenience wrapper; the actual middleware integration
    is handled via the `PermissionDependency` class in middleware.py.
    """
    def decorator(func):
        func._required_permission = permission
        return func
    return decorator
